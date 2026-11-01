//! Graphics preferences shared by the Esc menu and command-line overrides.

use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use vi_render::{wgpu::PresentMode, GraphicsBackend, ShadowMode, MIN_RENDER_SCALE};

use crate::args::Args;

pub const USER_GRAPHICS_FILE: &str = "graphics.user.ron";

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphicsSettings {
    /// Native graphics API. Unlike the other options it is read at start-up only, so
    /// changing it in the menu restarts the game.
    pub backend: GraphicsBackend,
    pub vsync: bool,
    /// Software frame limit while VSync is disabled. Zero means uncapped.
    pub fps_limit: u32,
    pub fullscreen: bool,
    pub render_scale: f32,
    /// One traces every pixel; two/four update one pixel per block each frame.
    #[serde(deserialize_with = "read_render_mode")]
    pub progressive: u32,
    pub gi: bool,
    /// Sun shadow quality, independent of render resolution.
    pub shadows: ShadowMode,
    pub ray_cost: bool,
    /// Rasterize primary hits within this many world voxels, 0 = trace every pixel.
    /// Used by Standard and Cached Progressive rendering.
    pub raster_near: u32,
    /// Radius for separate scene objects, in metres.
    pub object_draw_radius_m: u32,
    /// Experimental greedy meshing of coplanar near-raster faces.
    pub greedy_meshing: bool,
    /// Light dust accompanying moving voxels.
    pub dust: bool,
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
            backend: GraphicsBackend::Auto,
            vsync: true,
            fps_limit: 60,
            fullscreen: false,
            render_scale: 1.0,
            progressive: 1,
            gi: false,
            shadows: ShadowMode::Hard,
            ray_cost: false,
            raster_near: 0,
            object_draw_radius_m: 64,
            greedy_meshing: false,
            dust: true,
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
        let settings: Self = vi_core::assets::load_ron(path)?;
        if !(MIN_RENDER_SCALE..=1.0).contains(&settings.render_scale) {
            bail!("render scale must be in {MIN_RENDER_SCALE}..1");
        }
        if ![1, 2].contains(&settings.progressive) {
            bail!("render mode must be standard or cached");
        }
        if !settings.fog_density.is_finite() || !(0.0..=1.0).contains(&settings.fog_density)
            || settings.fog_color.iter().any(|c| !c.is_finite() || !(0.0..=1.0).contains(c)) {
            bail!("fog density and RGB channels must be in 0..1");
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
        }
        if let Some(block) = args.progressive {
            self.progressive = if block==1 {1} else {2};
        }
        if let Some(gi) = args.gi { self.gi = gi; }
        if let Some(shadows) = args.shadows {
            self.shadows = shadows;
        }
        if args.ray_cost {
            self.ray_cost = true;
        }
        if let Some(radius) = args.raster_near {
            self.raster_near = radius;
        }
        if args.greedy_meshing {
            self.greedy_meshing = true;
        }
        if let Some(dust) = args.dust {
            self.dust = dust;
        }
        if let Some(density) = args.fog_density { self.fog_density = density; }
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

/// Changes apply live. The caller saves them when this returns true (Resume).
pub fn draw(ctx: &egui::Context, settings: &mut GraphicsSettings, can_disable_vsync: bool) -> bool {
    let mut resume = false;
    egui::Modal::new(egui::Id::new("graphics settings")).show(ctx, |ui| {
        ui.set_width(400.0_f32.min((ctx.screen_rect().width() - 40.0).max(100.0)));
        egui::ScrollArea::vertical()
            .max_height((ctx.screen_rect().height() - 40.0).max(80.0))
            .show(ui, |ui| {
                ui.heading("Settings");
                ui.label("Changes apply immediately. Resume to save them.");
                ui.separator();
                egui::Grid::new("graphics options")
                    .num_columns(2)
                    .spacing([20.0, 12.0])
                    .show(ui, |ui| {
                        ui.label("Day / night cycle");
                        ui.checkbox(&mut settings.day_night_cycle, "Enable")
                            .on_hover_text("Pause or resume the Moon and Earth at their current positions.");
                        ui.end_row();

                        ui.label("Sound volume");
                        ui.add(egui::Slider::new(&mut settings.sound_volume, 0.0..=1.0)
                            .custom_formatter(|value, _| format!("{:.0}%", value * 100.0))
                            .custom_parser(|text| text.trim_end_matches('%').trim().parse::<f64>().ok().map(|value| value / 100.0)));
                        ui.end_row();

                        {
                            ui.label("Graphics API");
                            egui::ComboBox::from_id_salt("graphics api")
                                .selected_text(settings.backend.label())
                                .show_ui(ui, |ui| {
                                    for backend in GraphicsBackend::selectable() {
                                        ui.selectable_value(&mut settings.backend, *backend, backend.label());
                                    }
                                })
                                .response
                                .on_hover_text("Changing the API saves the settings and restarts the game at once; the current moon is not kept.");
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

                            ui.label("Fullscreen");
                            ui.checkbox(&mut settings.fullscreen, "Borderless");
                            ui.end_row();
                        }

                        ui.label("Render resolution");
                        egui::ComboBox::from_id_salt("render resolution")
                            .selected_text(format!("{:.0}%", settings.render_scale * 100.0))
                            .show_ui(ui, |ui| {
                                for scale in [1.0, 0.75, 0.5, 0.35, 0.25] {
                                    ui.selectable_value(&mut settings.render_scale, scale, format!("{:.0}%", scale * 100.0));
                                }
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
                            .on_hover_text("Indirect diffuse lighting with a separate GPU budget. Off releases GI history buffers.");
                        ui.end_row();

                        ui.label("Shadows");
                        egui::ComboBox::from_id_salt("shadow mode")
                            .selected_text(shadow_name(settings.shadows))
                            .show_ui(ui, |ui| {
                                for mode in [ShadowMode::Hard, ShadowMode::Off] {
                                    ui.selectable_value(&mut settings.shadows, mode, shadow_name(mode));
                                }
                            });
                        ui.end_row();

                        ui.label("Object draw radius").on_hover_text("Hides building blocks and glTF models beyond this distance from their bounds.");
                        ui.add(egui::Slider::new(&mut settings.object_draw_radius_m, 16..=256).suffix(" m"));
                        ui.end_row();

                        ui.label("Near rasterization").on_hover_text(
                            "Rasterizes nearby voxel faces with a projected area of at least 2 internal pixels squared. Smaller faces use rays. Works with Standard and Cached Progressive. Off also hides terrain triangles in wireframe."
                        );
                        {
                            egui::ComboBox::from_id_salt("near rasterization")
                                .selected_text(raster_name(settings.raster_near))
                                .show_ui(ui, |ui| {
                                    for radius in [0, 64, vi_render::DEFAULT_RASTER_RADIUS, 256] {
                                        ui.selectable_value(&mut settings.raster_near, radius, raster_name(radius));
                                    }
                                });
                        }
                        ui.end_row();

                        ui.add_enabled(settings.raster_near > 0, egui::Label::new("↳ Greedy Meshing (experimental)"));
                        ui.add_enabled(settings.raster_near > 0, egui::Checkbox::new(&mut settings.greedy_meshing, "Enable"))
                            .on_hover_text("Merges coplanar voxel faces of the same material while near rasterization is enabled. Destruction rebuilds affected regions. Performance is experimental.");
                        ui.end_row();

                        ui.label("Dust");
                        ui.checkbox(&mut settings.dust, "Enable")
                            .on_hover_text("Light rising dust accompanies moving voxel particles. Independent of terrain meshing.");
                        ui.end_row();

                        ui.label("Helmet");
                        ui.checkbox(&mut settings.player_model_visible, "Show");
                        ui.end_row();

                        ui.label("Fog density");
                        ui.add(egui::DragValue::new(&mut settings.fog_density).range(0.0..=1.0).speed(0.001).max_decimals(3).suffix(" / m"))
                            .on_hover_text("Fog density per metre. Zero disables fog. Applies immediately in every rendering mode.");
                        ui.end_row();
                        ui.label("Fog color");
                        ui.color_edit_button_rgb(&mut settings.fog_color)
                            .on_hover_text("Scattering color of the fog. Applies immediately and is saved with the graphics settings.");
                        ui.end_row();
                    });
                ui.add_space(8.0);
                {
                    ui.small("0 FPS removes the software limit. VSync follows the display refresh rate.");
                    if !settings.vsync && !can_disable_vsync {
                        ui.colored_label(egui::Color32::YELLOW, "This graphics backend requires VSync.");
                    }
                }
                if settings.progressive != 1 {
                    ui.small("Full-resolution geometry reuse. Moving views refresh within four frames; scene edits update immediately.");
                }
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
    });
    resume
}

pub fn raster_name(radius: u32) -> String {
    if radius == 0 {
        "Off".into()
    } else {
        format!("{:.1} m", radius as f32 * vi_core::units::WORLD_VOXEL_SIZE_M)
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
        assert_eq!(settings, GraphicsSettings::default());
        assert!(!ron::to_string(&settings).unwrap().contains("fog_distance"));
    }

    #[test]
    fn graphics_api_choice_is_saved_and_defaults_to_auto() {
        assert_eq!(ron::from_str::<GraphicsSettings>("(vsync: false)").unwrap().backend, GraphicsBackend::Auto);
        for backend in [GraphicsBackend::Auto, GraphicsBackend::Vulkan, GraphicsBackend::Dx12] {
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
    fn dust_and_greedy_meshing_preserve_legacy_settings() {
        for legacy in ["Voxels", "Spheres", "Smoke"] {
            let old: GraphicsSettings = ron::from_str(&format!("(smooth_voxels: true, particles: {legacy})")).unwrap();
            assert!(!old.greedy_meshing);
            assert!(old.dust);
        }
        for greedy in [false, true] {
            for dust in [false, true] {
                let settings = GraphicsSettings { greedy_meshing: greedy, dust,
                    fog_density: 0.010, fog_color: [0.1, 0.4, 0.9], ..Default::default() };
                let saved = ron::to_string(&settings).unwrap();
                assert!(!saved.contains("particles:"));
                assert!(!saved.contains("smooth_voxels:"));
                assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap(), settings);
                let _ = egui::Context::default().run(Default::default(), |ctx| { draw(ctx, &mut settings.clone(), true); });
            }
        }
    }
}
