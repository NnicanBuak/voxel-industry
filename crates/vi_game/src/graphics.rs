//! Graphics preferences shared by the Esc menu and command-line overrides.

use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use vi_render::{wgpu::PresentMode, GraphicsBackend, ShadowMode, MIN_RENDER_SCALE, PROGRESSIVE_SAMPLES};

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
    pub progressive: u32,
    /// Sun shadow quality, independent of render resolution.
    pub shadows: ShadowMode,
    pub ray_cost: bool,
    /// Rasterize primary hits within this many world voxels, 0 = trace every pixel.
    /// Applies only without progressive rendering.
    pub raster_near: u32,
    /// Experimental smoothed occupancy surface; flights remain voxel cubes.
    pub smooth_voxels: bool,
    /// Light dust accompanying moving voxels, independently of Smooth.
    pub dust: bool,
    /// Distance from the camera at which volumetric fog starts, metres.
    pub fog_distance_m: f32,
    /// Extinction per metre; zero disables fog.
    pub fog_density: f32,
    /// Linear RGB scattering tint, edited with egui's linear RGB picker.
    pub fog_color: [f32; 3],
    pub player_model_visible: bool,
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
            shadows: ShadowMode::Soft,
            ray_cost: false,
            raster_near: 0,
            smooth_voxels: false,
            dust: true,
            fog_distance_m: 23.0,
            fog_density: 0.020,
            fog_color: [0.73046, 0.83880, 0.91310],
            player_model_visible: true,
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
        if ![PROGRESSIVE_SAMPLES, 1, 2, 4].contains(&settings.progressive) {
            bail!("progressive mode must be 0 (samples), 1, 2 or 4");
        }
        if !settings.fog_distance_m.is_finite() || settings.fog_distance_m < 0.0
            || !settings.fog_density.is_finite() || !(0.0..=1.0).contains(&settings.fog_density)
            || settings.fog_color.iter().any(|c| !c.is_finite() || !(0.0..=1.0).contains(c)) {
            bail!("fog distance must be finite and nonnegative; density and RGB channels must be in 0..1");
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
            self.progressive = block;
        }
        if let Some(shadows) = args.shadows {
            self.shadows = shadows;
        }
        if args.ray_cost {
            self.ray_cost = true;
        }
        if let Some(radius) = args.raster_near {
            self.raster_near = radius;
        }
        if args.smooth_voxels {
            self.smooth_voxels = true;
        }
        if let Some(dust) = args.dust {
            self.dust = dust;
        }
        if let Some(distance) = args.fog_distance_m { self.fog_distance_m = distance; }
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
        ui.set_width(400.0);
        ui.heading("Graphics");
        ui.label("Changes apply immediately. Resume to save them.");
        ui.separator();
        egui::Grid::new("graphics options")
            .num_columns(2)
            .spacing([20.0, 12.0])
            .show(ui, |ui| {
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

                ui.label("Render resolution");
                egui::ComboBox::from_id_salt("render resolution")
                    .selected_text(format!("{:.0}%", settings.render_scale * 100.0))
                    .show_ui(ui, |ui| {
                        for scale in [1.0, 0.75, 0.5, 0.35, 0.25] {
                            ui.selectable_value(&mut settings.render_scale, scale, format!("{:.0}%", scale * 100.0));
                        }
                    });
                ui.end_row();

                ui.label("Progressive rendering");
                egui::ComboBox::from_id_salt("progressive rendering")
                    .selected_text(progressive_name(settings.progressive))
                    .show_ui(ui, |ui| {
                        for block in [1, 2, 4, PROGRESSIVE_SAMPLES] {
                            ui.selectable_value(&mut settings.progressive, block, progressive_name(block));
                        }
                    });
                ui.end_row();

                ui.label("Shadows");
                egui::ComboBox::from_id_salt("shadow mode")
                    .selected_text(shadow_name(settings.shadows))
                    .show_ui(ui, |ui| {
                        for mode in [ShadowMode::Soft, ShadowMode::Hard, ShadowMode::Off] {
                            ui.selectable_value(&mut settings.shadows, mode, shadow_name(mode));
                        }
                    });
                ui.end_row();

                ui.label("Near rasterization");
                ui.add_enabled_ui(settings.progressive == 1, |ui| {
                    egui::ComboBox::from_id_salt("near rasterization")
                        .selected_text(raster_name(settings.raster_near))
                        .show_ui(ui, |ui| {
                            for radius in [0, 128, vi_render::DEFAULT_RASTER_RADIUS, 512] {
                                ui.selectable_value(&mut settings.raster_near, radius, raster_name(radius));
                            }
                        });
                });
                ui.end_row();

                ui.label("Smooth voxels (experimental)");
                ui.checkbox(&mut settings.smooth_voxels, "Enable")
                    .on_hover_text("Renders only the smoothed occupancy surface. Isolated voxels are hidden. Turns ambient occlusion (AO) and near rasterization off.");
                ui.end_row();

                ui.label("Dust");
                ui.checkbox(&mut settings.dust, "Enable")
                    .on_hover_text("Light rising dust accompanies moving voxel particles. Works with Smooth on or off.");
                ui.end_row();

                ui.label("Player body and arms");
                ui.checkbox(&mut settings.player_model_visible, "Show");
                ui.end_row();

                ui.label("Volumetric Fog distance");
                ui.add(egui::DragValue::new(&mut settings.fog_distance_m).range(0.0..=10000.0).speed(1.0).suffix(" m"))
                    .on_hover_text("Distance from the camera where fog starts. Set it near the FarFields transition to soften distant terrain.");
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
        ui.small("0 FPS removes the software limit. VSync follows the display refresh rate.");
        if !settings.vsync && !can_disable_vsync {
            ui.colored_label(egui::Color32::YELLOW, "This graphics backend requires VSync.");
        }
        if settings.progressive == PROGRESSIVE_SAMPLES {
            ui.small("Full-resolution surfaces and lighting every frame. Soft shadows refine over time; camera movement reprojects lighting, and moving voxels do not restart the whole image.");
            ui.small("Soft Shades benefit most; Hard Shades and Off have no noise to average.");
        } else if settings.progressive > 1 {
            ui.small(format!(
                "A still view reaches full detail after {} frames. Moving views have coarser detail.",
                settings.progressive * settings.progressive
            ));
            ui.small("Recommended: Hard Shades to avoid stretched shadow dithering in progressive blocks.");
        }
        ui.add_space(8.0);
        ui.collapsing("Renderer diagnostics", |ui| {
            ui.checkbox(&mut settings.ray_cost, "Show ray traversal cost");
            ui.small("Green: exact voxels. Blue: far field. Red: missed.");
            ui.small("Brighter pixels require more traversal steps.");
        });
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

pub fn raster_name(radius: u32) -> String {
    if radius == 0 {
        "Off".into()
    } else {
        format!("{:.1} m", radius as f32 * vi_core::units::WORLD_VOXEL_SIZE_M)
    }
}

pub fn shadow_name(mode: ShadowMode) -> &'static str {
    match mode {
        ShadowMode::Soft => "Soft Shades",
        ShadowMode::Hard => "Hard Shades",
        ShadowMode::Off => "Off",
    }
}

fn progressive_name(block: u32) -> &'static str {
    match block {
        PROGRESSIVE_SAMPLES => "Samples (full resolution)",
        2 => "2 x 2 (4 frames)",
        4 => "4 x 4 (16 frames)",
        _ => "Off (full frame)",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(old.shadows, ShadowMode::Soft);
        let text = ron::to_string(&GraphicsSettings { shadows: ShadowMode::Off, ..Default::default() }).unwrap();
        assert_eq!(ron::from_str::<GraphicsSettings>(&text).unwrap().shadows, ShadowMode::Off);
    }

    #[test]
    fn dust_is_independent_of_smooth_and_legacy_particle_settings() {
        for legacy in ["Voxels", "Spheres", "Smoke"] {
            let old: GraphicsSettings = ron::from_str(&format!("(smooth_voxels: false, particles: {legacy})")).unwrap();
            assert!(!old.smooth_voxels);
            assert!(old.dust);
        }
        for smooth in [false, true] {
            for dust in [false, true] {
                let settings = GraphicsSettings { smooth_voxels: smooth, dust,
                    fog_distance_m: 60.0, fog_density: 0.010, fog_color: [0.1, 0.4, 0.9], ..Default::default() };
                let saved = ron::to_string(&settings).unwrap();
                assert!(!saved.contains("particles:"));
                assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap(), settings);
                let _ = egui::Context::default().run(Default::default(), |ctx| { draw(ctx, &mut settings.clone(), true); });
            }
        }
    }
}
