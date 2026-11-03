//! Graphics preferences shared by the Esc menu and command-line overrides.

use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use vi_render::{wgpu::PresentMode, GraphicsBackend, ShadowMode, MIN_RENDER_SCALE};

use crate::args::Args;
use crate::quality::{Preset, Quality, QualityOptions};

pub const USER_GRAPHICS_FILE: &str = "graphics.user.ron";

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphicsSettings {
    pub impostor_lod: vi_render::ImpostorLodSettings,
    pub normal_strength: f32,
    pub normal_filter_radius: u32,
    pub normal_interpolation: bool,
    /// Manual opt-in, deliberately excluded from quality presets and auto calibration.
    pub svo: bool,
    /// Native graphics API. Unlike the other options it is read at start-up only, so
    /// changing it in the menu restarts the game.
    pub backend: GraphicsBackend,
    /// How the quality options (resolution, shadows, GI, object radius, dust) were chosen. A file
    /// saved before presets existed keeps its hand-picked options.
    #[serde(default = "legacy_quality")]
    pub quality: Quality,
    /// Adapter the automatic preset was measured on (`quality::adapter_key`), and the preset it chose.
    pub auto_adapter: u64,
    pub auto_preset: Option<Preset>,
    pub vsync: bool,
    /// Software frame limit while VSync is disabled. Zero means uncapped.
    pub fps_limit: u32,
    pub fullscreen: bool,
    /// Monitor the window opens on: zero leaves the choice to the system, `n` is the n-th monitor
    /// of the system's list. Applies live (the window moves, or the fullscreen switches monitors).
    pub monitor: u32,
    /// Internal render height in pixels, chosen from `RESOLUTIONS`; zero renders at the window size.
    /// The width follows the window's aspect ratio. Never above the window: there is no upscaling.
    pub render_height: u32,
    /// Fraction of the window rendered when `render_height` is zero. Set by `--render-scale` and
    /// by files saved before the resolution list existed; the menu replaces it.
    pub render_scale: f32,
    /// Scale applied to the last frame, for the HUD; recomputed every frame, never saved.
    #[serde(skip)]
    pub scale_in_use: f32,
    /// One traces every frame; two reuses geometry through Cached Progressive.
    #[serde(deserialize_with = "read_render_mode")]
    pub progressive: u32,
    pub gi: bool,
    /// Sun shadow quality, independent of render resolution.
    pub shadows: ShadowMode,
    pub ray_cost: bool,
    /// Command-line only, never saved: see `--exact-voxels`.
    #[serde(skip)]
    pub exact_voxels: bool,
    /// Hardware ray tracing: automatic when ray query is supported, or forced on or off.
    pub ray_tracing: RayTracing,
    /// Command-line only, never saved: `--render-mode rt|dda|standard` overrides `ray_tracing`.
    /// Hardware rays trace resident voxels; the hybrid terrain path supplies the far field.
    #[serde(skip)]
    pub tracer: vi_render::RenderMode,
    /// Multiplier of the mouse look speed, within `MOUSE_SENSITIVITY_RANGE`.
    pub mouse_sensitivity: f32,
    /// Command-line only: `--rt-split`, blocks per region axis in the RT acceleration structure.
    #[serde(skip)]
    pub rt_split: u32,
    /// Radius for separate scene objects, in metres.
    pub object_draw_radius_m: u32,
    /// Light dust accompanying moving voxels.
    pub dust: bool,
    /// Specular reflections of the voxel world in glTF models, and the voxel material model.
    pub reflections: bool,
    /// Shadows cast by buildings and glTF models.
    pub object_shadows: ObjectShadows,
    /// Side of the sun depth map of object shadows, texels (one of `OBJECT_SHADOW_RESOLUTIONS`).
    pub object_shadow_resolution: u32,
    /// Extinction per metre; zero disables fog.
    pub fog_density: f32,
    /// Linear RGB scattering tint, edited with egui's linear RGB picker.
    pub fog_color: [f32; 3],
    /// Advance the lunar orbit, lunar spin and Earth rotation.
    pub day_night_cycle: bool,
    pub player_model_visible: bool,
    /// Master gain for all game sounds, from silence to the original level.
    pub sound_volume: f32,
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self {
            impostor_lod: Default::default(),
            normal_strength: 0.5,
            normal_filter_radius: 1,
            normal_interpolation: false,
            svo: false,
            backend: GraphicsBackend::Auto,
            quality: Quality::Auto,
            auto_adapter: 0,
            auto_preset: None,
            vsync: true,
            fps_limit: 60,
            fullscreen: true,
            monitor: 0,
            render_height: 0,
            render_scale: 1.0,
            scale_in_use: 1.0,
            progressive: 2,
            gi: false,
            shadows: ShadowMode::Hard,
            ray_cost: false,
            exact_voxels: false,
            ray_tracing: RayTracing::Auto,
            tracer: vi_render::RenderMode::Standard,
            mouse_sensitivity: 1.0,
            rt_split: 1,
            object_draw_radius_m: 64,
            dust: true,
            reflections: true,
            object_shadows: ObjectShadows::Hard,
            object_shadow_resolution: 4096,
            fog_density: 0.020,
            fog_color: [0.564712, 0.715694, 0.822786],
            day_night_cycle: true,
            player_model_visible: true,
            sound_volume: 1.0,
        }
    }
}

impl GraphicsSettings {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let mut settings: Self = vi_core::assets::load_ron(path)?;
        settings.impostor_lod = settings.impostor_lod.validated();
        if !(MIN_RENDER_SCALE..=1.0).contains(&settings.render_scale) {
            bail!("render scale must be in {MIN_RENDER_SCALE}..1");
        }
        if settings.render_height != 0 && !(120..=4320).contains(&settings.render_height) {
            bail!("render height must be 0 (window size) or 120..4320 pixels");
        }
        if ![1, 2].contains(&settings.progressive) {
            bail!("render mode must be standard or cached");
        }
        if !settings.fog_density.is_finite() || !(0.0..=1.0).contains(&settings.fog_density)
            || settings.fog_color.iter().any(|c| !c.is_finite() || !(0.0..=1.0).contains(c)) {
            bail!("fog density and RGB channels must be in 0..1");
        }
        if !settings.mouse_sensitivity.is_finite() || !MOUSE_SENSITIVITY_RANGE.contains(&settings.mouse_sensitivity) {
            bail!("mouse sensitivity must be in {}..{}", MOUSE_SENSITIVITY_RANGE.start(), MOUSE_SENSITIVITY_RANGE.end());
        }
        if !settings.sound_volume.is_finite() || !(0.0..=1.0).contains(&settings.sound_volume) {
            bail!("sound volume must be in 0..1");
        }
        Ok(settings)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let pretty = ron::ser::PrettyConfig::new().struct_names(false);
        let text =
            ron::ser::to_string_pretty(self, pretty).context("serializing graphics settings")?;
        std::fs::write(
            path,
            format!("// Saved by the Esc graphics menu.\n{text}\n"),
        )
        .with_context(|| format!("writing {}", path.display()))
    }

    pub fn apply_args(&mut self, args: &Args) {
        // First, so that explicit options below refine the preset.
        match args.quality {
            Some(Quality::Preset(preset)) => self.choose_preset(preset),
            Some(Quality::Auto) => self.choose_auto_quality(),
            Some(Quality::Custom) | None => {}
        }
        if let Some(backend) = args.backend {
            self.backend = backend;
        }
        if let Some(vsync) = args.vsync {
            self.vsync = vsync;
        }
        if let Some(limit) = args.fps_limit {
            self.fps_limit = limit;
        }
        if let Some(scale) = args.render_scale {
            self.render_scale = scale;
            self.render_height = 0;
        }
        if let Some(height) = args.render_height {
            self.render_height = height;
        }
        if let Some(block) = args.progressive {
            self.progressive = if block==1 {1} else {2};
        }
        if let Some(gi) = args.gi { self.gi = gi; }
        if let Some(svo) = args.svo { self.svo = svo; }
        if let Some(reflections) = args.reflections { self.reflections = reflections; }
        if let Some(shadows) = args.shadows {
            self.shadows = shadows;
        }
        if args.ray_cost {
            self.ray_cost = true;
        }
        if args.exact_voxels {
            self.exact_voxels = true;
        }
        if let Some(tracer) = args.tracer {
            self.tracer = tracer;
            match tracer {
                vi_render::RenderMode::Standard => self.ray_tracing = RayTracing::Off,
                vi_render::RenderMode::Rt => self.ray_tracing = RayTracing::On,
                vi_render::RenderMode::Dda => {}
            }
        }
        if let Some(split) = args.rt_split {
            self.rt_split = split;
        }
        if let Some(mode) = args.object_shadows {
            self.object_shadows = mode;
        }
        if let Some(enabled) = args.model_shadows {
            self.object_shadows = if enabled { ObjectShadows::Hard } else { ObjectShadows::Off };
        }
        if let Some(dust) = args.dust {
            self.dust = dust;
        }
        if let Some(density) = args.fog_density { self.fog_density = density; }
    }

    /// Fraction of a window `window_height` pixels tall that is rendered, within the supported range.
    pub fn effective_scale(&self, window_height: u32) -> f32 {
        let scale = if self.render_height == 0 {
            self.render_scale
        } else {
            self.render_height as f32 / window_height.max(1) as f32
        };
        scale.clamp(MIN_RENDER_SCALE, 1.0)
    }

    /// The tracer to draw with. The diagnostic DDA mode and the command-line choice win; otherwise
    /// the setting decides, and `device_has_ray_query` says whether the GPU was opened for RT.
    pub fn resolve_tracer(&self, device_has_ray_query: bool) -> vi_render::RenderMode {
        use vi_render::RenderMode;
        if self.tracer == RenderMode::Dda {
            return RenderMode::Dda;
        }
        match self.ray_tracing {
            RayTracing::Off => RenderMode::Standard,
            RayTracing::On => RenderMode::Rt,
            RayTracing::Auto if device_has_ray_query => RenderMode::Rt,
            RayTracing::Auto => RenderMode::Standard,
        }
    }

    /// Applies a preset by hand: the choice stays fixed until another one is made.
    pub fn choose_preset(&mut self, preset: Preset) {
        preset.options().apply(self);
        self.quality = Quality::Preset(preset);
    }

    /// Switches a preset to Custom when its options were edited by hand. A change of the quality
    /// choice itself (a preset picked from the list) is not an edit.
    pub fn note_manual_edit(&mut self, before: QualityOptions, quality_before: Quality) {
        if self.quality == quality_before && self.quality != Quality::Custom && QualityOptions::of(self) != before {
            self.quality = Quality::Custom;
        }
    }

    /// Returns to automatic quality; the next frames measure the adapter again.
    pub fn choose_auto_quality(&mut self) {
        self.quality = Quality::Auto;
        self.auto_adapter = 0;
        self.auto_preset = None;
    }

    pub fn frame_interval(&self) -> Option<Duration> {
        (!self.vsync && self.fps_limit > 0)
            .then(|| Duration::from_secs_f64(1.0 / self.fps_limit as f64))
    }

    pub fn present_mode(&self, supported: &[PresentMode]) -> PresentMode {
        if !self.vsync {
            for mode in [PresentMode::Immediate, PresentMode::Mailbox] {
                if supported.contains(&mode) {
                    return mode;
                }
            }
        }
        // Fifo is guaranteed by wgpu and never tears, unlike adaptive AutoVsync.
        PresentMode::Fifo
    }
}

/// What the menu needs to know about the machine and the window.
pub struct MenuEnv<'a> {
    pub calibration_status: Option<&'a str>,
    /// Window size in pixels; the render resolution list is built from it.
    pub window: (u32, u32),
    /// Labels of the connected monitors, in the system's order.
    pub monitors: &'a [String],
    pub can_disable_vsync: bool,
    /// Confirmed API support, or None when the adapter could not be identified.
    pub ray_tracing_support: Option<bool>,
    /// Graphics API the device was opened with, for the label of an automatic choice.
    pub backend: &'a str,
    /// Label of the monitor the window is on, in the same form as `monitors`.
    pub current_monitor: Option<&'a str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tab {
    Display,
    Graphics,
    Game,
    Controls,
    Sound,
}

impl Tab {
    const ALL: [Tab; 5] = [Tab::Display, Tab::Graphics, Tab::Game, Tab::Controls, Tab::Sound];

    fn label(self) -> &'static str {
        match self {
            Self::Display => "Display",
            Self::Graphics => "Graphics",
            Self::Game => "Game",
            Self::Controls => "Controls",
            Self::Sound => "Sound",
        }
    }
}

/// Changes apply live. The caller saves them when this returns true (Resume).
pub fn draw(ctx: &egui::Context, settings: &mut GraphicsSettings, env: &MenuEnv) -> bool {
    let mut resume = false;
    egui::Modal::new(egui::Id::new("graphics settings")).show(ctx, |ui| {
        ui.set_width(440.0_f32.min((ctx.content_rect().width() - 40.0).max(100.0)));
        ui.heading("Settings");
        ui.label("Changes apply immediately. Resume to save them.");
        let tab_id = egui::Id::new("settings tab");
        let mut tab = ctx.data_mut(|data| data.get_temp::<Tab>(tab_id)).unwrap_or(Tab::Display);
        ui.horizontal(|ui| {
            for candidate in Tab::ALL {
                ui.selectable_value(&mut tab, candidate, candidate.label());
            }
        });
        ctx.data_mut(|data| data.insert_temp(tab_id, tab));
        ui.separator();
        let before = QualityOptions::of(settings);
        let quality_before = settings.quality;
        egui::ScrollArea::vertical()
            .max_height((ctx.content_rect().height() - 160.0).max(80.0))
            .show(ui, |ui| {
                let grid = egui::Grid::new(("settings grid", tab.label())).num_columns(2).spacing([20.0, 12.0]);
                match tab {
                    Tab::Display => display_tab(ui, grid, settings, env),
                    Tab::Graphics => {
                        graphics_tab(ui, grid, settings, env);
                        ui.checkbox(&mut settings.svo, "Разреженное дерево вокселей (SVO)")
                            .on_hover_text("Экспериментальный обход вокселей. Может ускорить или замедлить рендер в зависимости от сцены.");
                        ui.separator();
                        ui.label("Нормали природных поверхностей");
                        let mut enabled = settings.normal_strength > 0.0;
                        if ui.checkbox(&mut enabled, "Локальные нормали").changed() {
                            settings.normal_strength = if enabled { 0.5 } else { 0.0 };
                        }
                        ui.add_enabled_ui(enabled, |ui| {
                            ui.add(egui::Slider::new(&mut settings.normal_strength, 0.0..=1.0).text("Сила"));
                            ui.horizontal(|ui| {
                                ui.selectable_value(&mut settings.normal_filter_radius, 1, "3×3×3");
                                ui.selectable_value(&mut settings.normal_filter_radius, 2, "5×5×5");
                            });
                            ui.checkbox(&mut settings.normal_interpolation, "Интерполяция локального поля");
                        });
                    },
                    Tab::Game => game_tab(ui, grid, settings),
                    Tab::Controls => controls_tab(ui, grid, settings),
                    Tab::Sound => sound_tab(ui, grid, settings),
                }
            });
        settings.impostor_lod = settings.impostor_lod.validated();
        settings.note_manual_edit(before, quality_before);
        ui.add_space(8.0);
        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Defaults").clicked() {
                // The API is not a live option: resetting it would restart the game.
                *settings = GraphicsSettings { backend: settings.backend, ..GraphicsSettings::default() };
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                resume = ui.button("Resume [Esc]").clicked();
            });
        });
    });
    resume
}

fn display_tab(ui: &mut egui::Ui, grid: egui::Grid, settings: &mut GraphicsSettings, env: &MenuEnv) {
    grid.show(ui, |ui| {
        ui.label("Graphics API");
        egui::ComboBox::from_id_salt("graphics api")
            .selected_text(match settings.backend {
                GraphicsBackend::Auto => format!("Auto ({})", env.backend),
                chosen => chosen.label().to_owned(),
            })
            .show_ui(ui, |ui| {
                for backend in GraphicsBackend::selectable() {
                    ui.selectable_value(&mut settings.backend, *backend, backend.label());
                }
            })
            .response
            .on_hover_text("Changing the API saves the settings and restarts the game at once; the current moon is not kept.");
        ui.end_row();

        ui.label("Monitor");
        egui::ComboBox::from_id_salt("monitor")
            .selected_text(match (settings.monitor, env.current_monitor) {
                (0, Some(current)) => format!("Automatic ({current})"),
                (index, _) => monitor_name(index, env.monitors).to_owned(),
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut settings.monitor, 0, "Automatic");
                for (index, name) in env.monitors.iter().enumerate() {
                    ui.selectable_value(&mut settings.monitor, index as u32 + 1, name);
                }
            });
        ui.end_row();

        ui.label("Fullscreen");
        ui.checkbox(&mut settings.fullscreen, "Borderless");
        ui.end_row();

        ui.label("VSync");
        ui.checkbox(&mut settings.vsync, "Synchronize with the display");
        ui.end_row();

        ui.label("Frame limit without VSync");
        ui.add_enabled(
            !settings.vsync,
            egui::DragValue::new(&mut settings.fps_limit).range(0..=1000).suffix(" FPS"),
        );
        ui.end_row();

        render_resolution_row(ui, settings, env);
    });
    ui.add_space(8.0);
    ui.small("0 FPS removes the software limit. VSync follows the display refresh rate.");
    if !settings.vsync && !env.can_disable_vsync {
        ui.colored_label(egui::Color32::YELLOW, "This graphics backend requires VSync.");
    }
}

/// Shared by Display and Graphics so every preset option can be adjusted from Graphics.
fn render_resolution_row(ui: &mut egui::Ui, settings: &mut GraphicsSettings, env: &MenuEnv) {
    ui.label("Render resolution");
    egui::ComboBox::from_id_salt("render resolution")
        .selected_text(resolution_name(settings, env.window))
        .show_ui(ui, |ui| {
            // The window's own size comes first and follows the window when it is resized.
            let native = settings.render_height == 0 && settings.render_scale >= 1.0;
            if ui.selectable_label(native, format!("{}×{}", env.window.0, env.window.1)).clicked() {
                settings.render_height = 0;
                settings.render_scale = 1.0;
            }
            // Heights above the window would be upscaled, which the renderer does not do.
            for height in RESOLUTIONS.into_iter().rev().filter(|height| *height < env.window.1) {
                let label = format!("{}×{height}", resolution_width(height, env.window));
                if ui.selectable_label(settings.render_height == height, label).clicked() {
                    settings.render_height = height;
                    settings.render_scale = 1.0;
                }
            }
        })
        .response
        .on_hover_text("Internal resolution of the voxel world. It is stretched to the window, so lower values trade sharpness for speed.");
    ui.end_row();
}

fn graphics_tab(ui: &mut egui::Ui, grid: egui::Grid, settings: &mut GraphicsSettings, env: &MenuEnv) {
    if settings.quality == Quality::Auto && settings.auto_preset.is_none() {
        if let Some(status) = env.calibration_status {
            ui.small(status);
        }
    }
    grid.show(ui, |ui| {
        ui.label("Quality");
        egui::ComboBox::from_id_salt("quality preset")
            .selected_text(quality_name(settings))
            .show_ui(ui, |ui| {
                if ui.selectable_label(settings.quality == Quality::Auto, "Auto").clicked() {
                    settings.choose_auto_quality();
                }
                for preset in Preset::ALL {
                    if ui.selectable_label(settings.quality == Quality::Preset(preset), preset.label()).clicked() {
                        settings.choose_preset(preset);
                    }
                }
            })
            .response
            .on_hover_text("Auto measures this GPU once and settles on the highest preset that keeps the GPU frame within 14 ms (about 60 FPS). Presets also change render resolution and distant model quality, shown below. Editing any quality option switches to Custom.");
        ui.end_row();

        render_resolution_row(ui, settings, env);

        ui.label("Качество дальних моделей");
        egui::ComboBox::from_id_salt("impostor quality")
            .selected_text(format!("{:?}", settings.impostor_lod.quality))
            .show_ui(ui, |ui| {
                for quality in [vi_render::ImpostorQuality::Low, vi_render::ImpostorQuality::Medium, vi_render::ImpostorQuality::High] {
                    ui.selectable_value(&mut settings.impostor_lod.quality, quality, format!("{quality:?}"));
                }
            })
            .response
            .on_hover_text("Качество упрощённых изображений дальних моделей (импостеров). Пресеты Low/Medium используют соответствующее качество, High/Ultra — High.");
        ui.end_row();

        ui.label("Hardware Ray Tracing");
        ui.add_enabled_ui(env.ray_tracing_support != Some(false), |ui| {
            egui::ComboBox::from_id_salt("ray tracing")
                .selected_text(ray_tracing_name(settings, env))
                .show_ui(ui, |ui| {
                    for choice in RayTracing::ALL {
                        ui.selectable_value(&mut settings.ray_tracing, choice, choice.label());
                    }
                })
                .response
                .on_hover_text("Auto enables hardware ray tracing when supported. Nearby terrain uses hardware rays; distant terrain uses the shared terrain renderer.");
        });
        ui.end_row();

        ui.label("Render mode");
        egui::ComboBox::from_id_salt("progressive rendering")
            .selected_text(progressive_name(settings.progressive))
            .show_ui(ui, |ui| {
                for block in [1, 2] {
                    ui.selectable_value(&mut settings.progressive, block, progressive_name(block));
                }
            });
        ui.end_row();

        ui.label("Global illumination");
        ui.checkbox(&mut settings.gi, "One diffuse bounce")
            .on_hover_text("Indirect diffuse light: one ray per four pixels each frame, accumulated over time and smoothed. Runs on the ray tracing path of GPUs that support it (Auto switches to it); other GPUs keep the older screen cache. Off releases its buffers.");
        ui.end_row();

        ui.label("Voxel shadows");
        egui::ComboBox::from_id_salt("shadow mode")
            .selected_text(shadow_name(settings.shadows))
            .show_ui(ui, |ui| {
                for mode in [ShadowMode::Hard, ShadowMode::Off] {
                    ui.selectable_value(&mut settings.shadows, mode, shadow_name(mode));
                }
            });
        ui.end_row();

        ui.label("Object shadows");
        egui::ComboBox::from_id_salt("object shadows")
            .selected_text(settings.object_shadows.label())
            .show_ui(ui, |ui| {
                for mode in ObjectShadows::ALL {
                    ui.selectable_value(&mut settings.object_shadows, mode, mode.label());
                }
            })
            .response
            .on_hover_text("Shadows of buildings and glTF models. Hard Shadows follow the real triangles of the models. Pixelated draws the same shadow map but reads it per voxel cell, so shadows follow the voxel grid. Off casts none. Voxel shadows Off turns every shadow off.");
        ui.end_row();

        ui.label("Object shadow quality")
            .on_hover_text("Resolution of the sun depth map of object shadows. Higher is sharper but costs GPU memory and time when objects move. The map covers the object draw radius.");
        egui::ComboBox::from_id_salt("object shadow resolution")
            .selected_text(format!("{0}x{0}", settings.object_shadow_resolution))
            .show_ui(ui, |ui| {
                for size in OBJECT_SHADOW_RESOLUTIONS {
                    ui.selectable_value(&mut settings.object_shadow_resolution, size, format!("{size}x{size}"));
                }
            });
        ui.end_row();

        ui.label("Reflections");
        ui.checkbox(&mut settings.reflections, "Enable")
            .on_hover_text("Shiny glTF models mirror the terrain and buildings around them. One switch for models and voxels.");
        ui.end_row();

        ui.label("Object draw radius").on_hover_text("Hides building blocks and glTF models beyond this distance from their bounds.");
        ui.add(egui::Slider::new(&mut settings.object_draw_radius_m, 16..=256).suffix(" m"));
        ui.end_row();

        ui.label("Dust");
        ui.checkbox(&mut settings.dust, "Enable")
            .on_hover_text("Light rising dust accompanies moving voxel particles. Independent of terrain meshing.");
        ui.end_row();

        ui.label("Fog color");
        ui.color_edit_button_rgb(&mut settings.fog_color)
            .on_hover_text("Scattering color of the fog. Applies immediately and is saved with the graphics settings.");
        ui.end_row();
    });
    if env.ray_tracing_support == Some(false) {
        ui.add_space(8.0);
        ui.small("This GPU has no hardware ray tracing; the software tracer is used.");
    }
    if settings.progressive != 1 {
        ui.add_space(8.0);
        ui.small("Full-resolution geometry reuse. Moving views refresh within four frames; scene edits update immediately.");
    }
}

fn game_tab(ui: &mut egui::Ui, grid: egui::Grid, settings: &mut GraphicsSettings) {
    grid.show(ui, |ui| {
        ui.label("Day / night cycle");
        ui.checkbox(&mut settings.day_night_cycle, "Enable")
            .on_hover_text("Pause or resume the Moon and Earth at their current positions.");
        ui.end_row();

        ui.label("Helmet");
        ui.checkbox(&mut settings.player_model_visible, "Show");
        ui.end_row();
    });
}

fn controls_tab(ui: &mut egui::Ui, grid: egui::Grid, settings: &mut GraphicsSettings) {
    grid.show(ui, |ui| {
        ui.label("Mouse sensitivity");
        ui.add(egui::Slider::new(&mut settings.mouse_sensitivity, MOUSE_SENSITIVITY_RANGE)
            .custom_formatter(|value, _| format!("{value:.2}×")));
        ui.end_row();
    });
}

fn sound_tab(ui: &mut egui::Ui, grid: egui::Grid, settings: &mut GraphicsSettings) {
    grid.show(ui, |ui| {
        ui.label("Sound volume");
        ui.add(egui::Slider::new(&mut settings.sound_volume, 0.0..=1.0)
            .custom_formatter(|value, _| format!("{:.0}%", value * 100.0))
            .custom_parser(|text| text.trim_end_matches('%').trim().parse::<f64>().ok().map(|value| value / 100.0)));
        ui.end_row();
    });
}

/// Selectable sides of the object shadow depth map, texels.
pub const OBJECT_SHADOW_RESOLUTIONS: [u32; 4] = [1024, 2048, 4096, 8192];

/// Shadows cast by models and buildings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObjectShadows {
    /// Buildings and models cast no shadows.
    Off,
    /// A sun depth map of the real model triangles (saved as `Smooth` before this mode existed).
    #[default]
    #[serde(alias = "Smooth")]
    Hard,
    /// The same sun depth map, read once per voxel cell: shadows follow the voxel grid.
    Pixelated,
}

impl ObjectShadows {
    pub const ALL: [ObjectShadows; 3] = [ObjectShadows::Off, ObjectShadows::Hard, ObjectShadows::Pixelated];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Hard => "Hard Shadows",
            Self::Pixelated => "Pixelated",
        }
    }

    /// Whether the sun depth map of model triangles is drawn and read.
    pub fn triangle_map(self) -> bool {
        self != Self::Off
    }

    /// Whether the depth map is read per voxel cell instead of per texel.
    pub fn voxel_hulls(self) -> bool {
        self == Self::Pixelated
    }
}

/// How the voxel world is traced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RayTracing {
    /// Hardware ray tracing whenever the active graphics device supports ray query.
    #[default]
    Auto,
    Off,
    On,
}

impl RayTracing {
    pub const ALL: [RayTracing; 3] = [RayTracing::Auto, RayTracing::Off, RayTracing::On];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Off => "Off",
            Self::On => "On",
        }
    }
}

/// Multiplier of the mouse look speed.
pub const MOUSE_SENSITIVITY_RANGE: std::ops::RangeInclusive<f32> = 0.2..=3.0;

/// Unknown adapters remain selectable; a confirmed ray-query feature always takes precedence.
pub fn hardware_ray_tracing_support(kind: vi_render::wgpu::DeviceType, ray_query: bool) -> Option<bool> {
    if ray_query {
        Some(true)
    } else if kind == vi_render::wgpu::DeviceType::Other {
        None
    } else {
        Some(false)
    }
}

/// Ask every GPU adapter for ray query when available, including integrated and unknown GPUs.
pub fn gpu_may_support_ray_tracing(kind: vi_render::wgpu::DeviceType) -> bool {
    kind != vi_render::wgpu::DeviceType::Cpu
}

/// Popular internal resolutions by height. The width follows the window's aspect ratio.
pub const RESOLUTIONS: [u32; 8] = [360, 480, 540, 720, 900, 1080, 1440, 2160];

/// Width of a `height`-tall render of a `window`-sized view, rounded to an even number.
fn resolution_width(height: u32, window: (u32, u32)) -> u32 {
    let width = height as f32 * window.0.max(1) as f32 / window.1.max(1) as f32;
    (width / 2.0).round() as u32 * 2
}

/// The size that is rendered, as `width×height`.
fn resolution_name(settings: &GraphicsSettings, window: (u32, u32)) -> String {
    let height = if settings.render_height != 0 {
        settings.render_height.min(window.1)
    } else {
        (window.1 as f32 * settings.render_scale).round() as u32
    };
    if height >= window.1 {
        return format!("{}×{}", window.0, window.1);
    }
    format!("{}×{height}", resolution_width(height, window))
}

fn monitor_name(index: u32, monitors: &[String]) -> &str {
    match index {
        0 => "Automatic",
        n => monitors.get(n as usize - 1).map_or("Not connected", String::as_str),
    }
}

/// The ray tracing choice, with what Auto settled on.
fn ray_tracing_name(settings: &GraphicsSettings, env: &MenuEnv) -> String {
    if settings.ray_tracing != RayTracing::Auto {
        return settings.ray_tracing.label().to_owned();
    }
    match env.ray_tracing_support {
        Some(true) => "Auto (On)".to_owned(),
        Some(false) => "Auto (Off)".to_owned(),
        None => "Auto".to_owned(),
    }
}

fn legacy_quality() -> Quality {
    Quality::Custom
}

fn quality_name(settings: &GraphicsSettings) -> String {
    match (settings.quality, settings.auto_preset) {
        (Quality::Auto, Some(preset)) => format!("Auto ({})", preset.label()),
        (Quality::Auto, None) => "Auto (measuring)".to_owned(),
        (Quality::Preset(preset), _) => preset.label().to_owned(),
        (Quality::Custom, _) => "Custom".to_owned(),
    }
}

pub fn shadow_name(mode: ShadowMode) -> &'static str {
    match mode {
        ShadowMode::Hard => "Hard Shadows",
        ShadowMode::Off => "Off",
    }
}

fn progressive_name(block: u32) -> &'static str {
    if block==1 { "Standard" } else { "Cached Progressive" }
}

fn read_render_mode<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<u32,D::Error> {
    let old=u32::deserialize(deserializer)?;
    match old { 1=>Ok(1), 0|2|4=>Ok(2), _=>Err(serde::de::Error::custom("unknown render mode")) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sound_volume_defaults_and_round_trips() {
        let old: GraphicsSettings = ron::from_str("(vsync: false)").unwrap();
        assert_eq!(old.sound_volume, 1.0);
        for volume in [0.0, 0.35, 1.0] {
            let settings = GraphicsSettings { sound_volume: volume, ..Default::default() };
            let saved = ron::to_string(&settings).unwrap();
            assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap().sound_volume, volume);
        }
    }

    #[test]
    fn legacy_fog_distance_is_ignored_and_not_saved() {
        let settings: GraphicsSettings = ron::from_str("(fog_distance_m: 999.0)").unwrap();
        assert_eq!(settings, GraphicsSettings { quality: Quality::Custom, ..GraphicsSettings::default() });
        assert!(!ron::to_string(&settings).unwrap().contains("fog_distance"));
    }

    #[test]
    fn graphics_api_choice_is_saved_and_defaults_to_auto() {
        assert_eq!(ron::from_str::<GraphicsSettings>("(vsync: false)").unwrap().backend, GraphicsBackend::Auto);
        assert_eq!(ron::from_str::<GraphicsSettings>("(backend: dx12)").unwrap().backend, GraphicsBackend::Auto);
        for backend in [GraphicsBackend::Auto, GraphicsBackend::Vulkan, GraphicsBackend::Metal] {
            let text = ron::to_string(&GraphicsSettings { backend, ..Default::default() }).unwrap();
            assert_eq!(ron::from_str::<GraphicsSettings>(&text).unwrap().backend, backend);
        }
    }

    #[test]
    fn settings_saved_before_shadow_modes_still_load() {
        let old: GraphicsSettings = ron::from_str("(vsync: false, hard_shadows: true)").unwrap();
        assert!(!old.vsync);
        assert_eq!(old.shadows, ShadowMode::Hard);
        let text = ron::to_string(&GraphicsSettings { shadows: ShadowMode::Off, ..Default::default() }).unwrap();
        assert_eq!(ron::from_str::<GraphicsSettings>(&text).unwrap().shadows, ShadowMode::Off);
        let soft: GraphicsSettings = ron::from_str("(shadows: Soft)").unwrap();
        assert_eq!(soft.shadows, ShadowMode::Hard);
        let saved = ron::to_string(&soft).unwrap();
        assert!(!saved.contains("Soft"));
        assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap(), soft);
    }

    #[test]
    fn celestial_cycle_defaults_on_and_is_saved() {
        let old: GraphicsSettings = ron::from_str("(vsync: false)").unwrap();
        assert!(old.day_night_cycle);
        let settings = GraphicsSettings { day_night_cycle: false, ..Default::default() };
        let saved = ron::to_string(&settings).unwrap();
        assert!(!ron::from_str::<GraphicsSettings>(&saved).unwrap().day_night_cycle);
    }

    #[test]
    fn svo_requires_explicit_opt_in_and_presets_preserve_the_choice() {
        assert!(!GraphicsSettings::default().svo);
        assert!(!ron::from_str::<GraphicsSettings>("(vsync: false)").unwrap().svo);
        for enabled in [false, true] {
            let mut settings = GraphicsSettings { svo: enabled, ..Default::default() };
            let saved = ron::to_string(&settings).unwrap();
            assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap().svo, enabled);
            for preset in Preset::ALL {
                settings.choose_preset(preset);
                assert_eq!(settings.svo, enabled);
            }
            settings.choose_auto_quality();
            assert_eq!(settings.svo, enabled);
            for preset in Preset::ALL {
                preset.options().apply(&mut settings);
                assert_eq!(settings.svo, enabled, "auto calibration also applies these options");
            }
        }
    }

    #[test]
    fn render_height_picks_the_scale_from_the_window_and_never_upscales() {
        let mut settings = GraphicsSettings { render_height: 720, ..Default::default() };
        assert_eq!(settings.effective_scale(1080), 720.0 / 1080.0);
        assert_eq!(settings.effective_scale(720), 1.0);
        // A window smaller than the chosen height renders natively.
        assert_eq!(settings.effective_scale(540), 1.0);
        // Very low heights stop at the renderer's minimum scale.
        settings.render_height = 120;
        assert_eq!(settings.effective_scale(2160), MIN_RENDER_SCALE);
        // Without a height the fraction applies (command line, old files).
        let legacy = GraphicsSettings { render_scale: 0.5, ..Default::default() };
        assert_eq!(legacy.effective_scale(1080), 0.5);
    }

    #[test]
    fn render_height_is_saved_and_old_files_keep_their_scale_and_options() {
        let settings = GraphicsSettings { render_height: 1440, ..Default::default() };
        let saved = ron::to_string(&settings).unwrap();
        assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap().render_height, 1440);
        let old: GraphicsSettings = ron::from_str("(render_scale: 0.5, shadows: Off)").unwrap();
        assert_eq!((old.render_height, old.render_scale, old.quality), (0, 0.5, Quality::Custom));
    }

    #[test]
    fn cached_progressive_is_the_default_and_explicit_standard_is_preserved() {
        assert_eq!(GraphicsSettings::default().progressive, 2);
        let missing: GraphicsSettings = ron::from_str("(vsync: false)").unwrap();
        assert_eq!(missing.progressive, 2);
        let explicit: GraphicsSettings = ron::from_str("(progressive: 1)").unwrap();
        assert_eq!(explicit.progressive, 1);
        let saved = ron::to_string(&GraphicsSettings::default()).unwrap();
        assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap().progressive, 2);
    }

    #[test]
    fn ray_tracing_is_automatic_unless_chosen_or_forced_on_the_command_line() {
        use vi_render::RenderMode;
        let mut settings = GraphicsSettings::default();
        assert_eq!(settings.ray_tracing, RayTracing::Auto);
        assert_eq!(settings.resolve_tracer(true), RenderMode::Rt);
        settings.gi = true;
        assert_eq!(settings.resolve_tracer(true), RenderMode::Rt, "GI needs the G-buffer path");
        assert_eq!(settings.resolve_tracer(false), RenderMode::Standard);
        settings.gi = false;
        assert_eq!(settings.resolve_tracer(false), RenderMode::Standard);
        settings.ray_tracing = RayTracing::Off;
        assert_eq!(settings.resolve_tracer(true), RenderMode::Standard);
        settings.ray_tracing = RayTracing::On;
        assert_eq!(settings.resolve_tracer(false), RenderMode::Rt);
        // The diagnostic DDA mode wins over the setting.
        settings.tracer = RenderMode::Dda;
        assert_eq!(settings.resolve_tracer(true), RenderMode::Dda);
        // Files saved before the setting existed are automatic too.
        let old: GraphicsSettings = ron::from_str("(vsync: false)").unwrap();
        assert_eq!(old.ray_tracing, RayTracing::Auto);
    }

    #[test]
    fn hardware_rt_uses_features_and_keeps_unknown_adapters_selectable() {
        use vi_render::wgpu::DeviceType;
        for kind in [DeviceType::DiscreteGpu, DeviceType::IntegratedGpu, DeviceType::VirtualGpu, DeviceType::Other] {
            assert!(gpu_may_support_ray_tracing(kind));
            assert_eq!(hardware_ray_tracing_support(kind, true), Some(true));
        }
        assert!(!gpu_may_support_ray_tracing(DeviceType::Cpu));
        assert_eq!(hardware_ray_tracing_support(DeviceType::DiscreteGpu, false), Some(false));
        assert_eq!(hardware_ray_tracing_support(DeviceType::IntegratedGpu, false), Some(false));
        assert_eq!(hardware_ray_tracing_support(DeviceType::Cpu, false), Some(false));
        assert_eq!(hardware_ray_tracing_support(DeviceType::Other, false), None);
    }

    #[test]
    fn object_shadows_are_hard_by_default_and_saved() {
        let old: GraphicsSettings = ron::from_str("(vsync: false)").unwrap();
        assert_eq!(old.object_shadows, ObjectShadows::Hard);
        let smooth: GraphicsSettings = ron::from_str("(object_shadows: Smooth)").unwrap();
        assert_eq!(smooth.object_shadows, ObjectShadows::Hard);
        let saved = ron::to_string(&GraphicsSettings { object_shadows: ObjectShadows::Pixelated, ..Default::default() }).unwrap();
        assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap().object_shadows, ObjectShadows::Pixelated);
    }

    #[test]
    fn automatic_ray_tracing_names_what_it_chose() {
        let env = |ray_tracing_support| MenuEnv { calibration_status: None, window: (1920, 1080), monitors: &[], can_disable_vsync: true, ray_tracing_support, backend: "Vulkan", current_monitor: None };
        let mut settings = GraphicsSettings { ray_tracing: RayTracing::Auto, gi: false, ..Default::default() };
        assert_eq!(ray_tracing_name(&settings, &env(Some(true))), "Auto (On)");
        settings.gi = true;
        assert_eq!(ray_tracing_name(&settings, &env(Some(true))), "Auto (On)");
        assert_eq!(ray_tracing_name(&settings, &env(Some(false))), "Auto (Off)");
        assert_eq!(ray_tracing_name(&settings, &env(None)), "Auto");
        settings.ray_tracing = RayTracing::Off;
        assert_eq!(ray_tracing_name(&settings, &env(Some(true))), "Off");
    }

    #[test]
    fn mouse_sensitivity_defaults_to_one_and_round_trips() {
        let old: GraphicsSettings = ron::from_str("(vsync: false)").unwrap();
        assert_eq!(old.mouse_sensitivity, 1.0);
        let saved = ron::to_string(&GraphicsSettings { mouse_sensitivity: 2.5, ..Default::default() }).unwrap();
        assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap().mouse_sensitivity, 2.5);
    }

    #[test]
    fn a_fresh_install_is_automatic_and_presets_round_trip() {
        assert_eq!(GraphicsSettings::default().quality, Quality::Auto);
        let mut settings = GraphicsSettings::default();
        settings.choose_preset(Preset::Medium);
        let saved = ron::to_string(&settings).unwrap();
        let loaded = ron::from_str::<GraphicsSettings>(&saved).unwrap();
        assert_eq!(loaded.quality, Quality::Preset(Preset::Medium));
        assert_eq!(QualityOptions::of(&loaded), Preset::Medium.options());
        settings.auto_preset = Some(Preset::High);
        settings.choose_auto_quality();
        assert_eq!((settings.quality, settings.auto_preset, settings.auto_adapter), (Quality::Auto, None, 0));
    }

    #[test]
    fn resolution_list_widths_follow_the_window() {
        assert_eq!(resolution_width(1080, (1920, 1080)), 1920);
        assert_eq!(resolution_width(720, (1920, 1080)), 1280);
        assert_eq!(resolution_width(1080, (3440, 1440)), 2580);
        let settings = GraphicsSettings { render_height: 720, ..Default::default() };
        assert_eq!(resolution_name(&settings, (1920, 1080)), "1280×720");
        assert_eq!(resolution_name(&GraphicsSettings::default(), (1600, 900)), "1600×900");
        // A height above the window is shown as the window's size, which is what is rendered.
        assert_eq!(resolution_name(&GraphicsSettings { render_height: 1440, ..Default::default() }, (1600, 900)), "1600×900");
        assert!(RESOLUTIONS.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(monitor_name(0, &[]), "Automatic");
        assert_eq!(monitor_name(2, &["a".to_owned(), "b".to_owned()]), "b");
        assert_eq!(monitor_name(3, &["a".to_owned()]), "Not connected");
    }

    #[test]
    fn disabling_normals_is_custom_and_survives_save() {
        let mut settings = GraphicsSettings::default();
        settings.choose_preset(Preset::High);
        let before = QualityOptions::of(&settings);
        let quality = settings.quality;
        settings.normal_strength = 0.0;
        settings.note_manual_edit(before, quality);
        assert_eq!(settings.quality, Quality::Custom);
        let saved = ron::to_string(&settings).unwrap();
        let loaded: GraphicsSettings = ron::from_str(&saved).unwrap();
        assert_eq!(loaded.normal_strength, 0.0);
        assert_eq!(loaded.quality, Quality::Custom);
    }

    #[test]
    fn editing_an_option_switches_a_preset_to_custom() {
        let mut settings = GraphicsSettings::default();
        settings.choose_preset(Preset::High);
        let (before, quality) = (QualityOptions::of(&settings), settings.quality);
        settings.note_manual_edit(before, quality);
        assert_eq!(settings.quality, Quality::Preset(Preset::High));
        settings.gi = true;
        settings.note_manual_edit(before, quality);
        assert_eq!(settings.quality, Quality::Custom);
        // Auto behaves the same, but picking a preset in the same frame is not an edit.
        let mut auto = GraphicsSettings::default();
        let (before, quality) = (QualityOptions::of(&auto), auto.quality);
        auto.choose_preset(Preset::Low);
        auto.note_manual_edit(before, quality);
        assert_eq!(auto.quality, Quality::Preset(Preset::Low));
        auto.choose_auto_quality();
        auto.render_height = 720;
        auto.note_manual_edit(QualityOptions::of(&GraphicsSettings::default()), Quality::Auto);
        assert_eq!(auto.quality, Quality::Custom);
    }

    #[test]
    fn dust_preserves_legacy_settings() {
        for legacy in ["Voxels", "Spheres", "Smoke"] {
            let old: GraphicsSettings = ron::from_str(&format!("(smooth_voxels: true, particles: {legacy})")).unwrap();
            assert!(old.dust);
        }
        for dust in [false, true] {
            let settings = GraphicsSettings { dust,
                fog_density: 0.010, fog_color: [0.1, 0.4, 0.9], ..Default::default() };
            let saved = ron::to_string(&settings).unwrap();
            assert!(!saved.contains("particles:"));
            assert!(!saved.contains("smooth_voxels:"));
            assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap(), settings);
            egui::Context::default().run_ui(Default::default(), |ui| { draw(ui.ctx(), &mut settings.clone(), &MenuEnv { calibration_status: None, window: (1920, 1080), monitors: &["one".to_owned()], can_disable_vsync: true, ray_tracing_support: Some(true), backend: "Vulkan", current_monitor: Some("one") }); }).drop_without_applying_deltas();
        }
    }
}
