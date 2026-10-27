//! Graphics preferences shared by the Esc menu and command-line overrides.

use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use vi_render::{wgpu::PresentMode, MIN_RENDER_SCALE, PROGRESSIVE_SAMPLES};

use crate::args::Args;

pub const USER_GRAPHICS_FILE: &str = "graphics.user.ron";

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphicsSettings {
    pub vsync: bool,
    /// Software frame limit while VSync is disabled. Zero means uncapped.
    pub fps_limit: u32,
    pub fullscreen: bool,
    pub render_scale: f32,
    /// One traces every pixel; two/four update one pixel per block each frame.
    pub progressive: u32,
    /// A single sun ray without cone dithering, independent of render resolution.
    pub hard_shadows: bool,
    pub ray_cost: bool,
    pub player_model_visible: bool,
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self {
            vsync: true,
            fps_limit: 60,
            fullscreen: false,
            render_scale: 1.0,
            progressive: 1,
            hard_shadows: false,
            ray_cost: false,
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
        if args.ray_cost {
            self.ray_cost = true;
        }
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
                    .selected_text(shadow_name(settings.hard_shadows))
                    .show_ui(ui, |ui| {
                        for hard in [false, true] {
                            ui.selectable_value(&mut settings.hard_shadows, hard, shadow_name(hard));
                        }
                    });
                ui.end_row();

                ui.label("Player body and arms");
                ui.checkbox(&mut settings.player_model_visible, "Show");
                ui.end_row();
            });
        ui.add_space(8.0);
        ui.small("0 FPS removes the software limit. VSync follows the display refresh rate.");
        if !settings.vsync && !can_disable_vsync {
            ui.colored_label(egui::Color32::YELLOW, "This graphics backend requires VSync.");
        }
        if settings.progressive == PROGRESSIVE_SAMPLES {
            ui.small("Full resolution from the first frame. A still view averages more shadow samples every frame; any movement or world change restarts it.");
            ui.small("Soft Shades benefit most; Hard Shades have no noise to average.");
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
                *settings = GraphicsSettings::default();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                resume = ui.button("Resume [Esc]").clicked();
            });
        });
    });
    resume
}

pub fn shadow_name(hard: bool) -> &'static str {
    if hard { "Hard Shades" } else { "Soft Shades" }
}

fn progressive_name(block: u32) -> &'static str {
    match block {
        PROGRESSIVE_SAMPLES => "Samples (full resolution)",
        2 => "2 x 2 (4 frames)",
        4 => "4 x 4 (16 frames)",
        _ => "Off (full frame)",
    }
}
