//! World generator panel: edit the moon's settings with sliders, preview the surface, build a
//! new moon from them and save them for the next start.
//!
//! Saved settings go to `world.user.ron` beside the documented defaults in `world.ron`, which
//! stay untouched; at start-up the saved file wins when it exists.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use egui::{Color32, RichText};
use glam::Vec3;
use rayon::prelude::*;
use vi_core::config::{CraterOctave, LayerConfig, WorldConfig};
use vi_core::units::WORLD_VOXEL_SIZE_M;
use vi_core::{MaterialRegistry, MaterialState};

use crate::game::Game;

pub const DEFAULT_WORLD_FILE: &str = "world.ron";
pub const USER_WORLD_FILE: &str = "world.user.ron";

/// Preview edge, pixels.
const PREVIEW_SIZE: usize = 256;
/// Quiet time after the last slider change before the preview is rebuilt.
const PREVIEW_DEBOUNCE: Duration = Duration::from_millis(150);
/// Relief exaggeration in the preview; real hills are a fraction of a percent of the radius.
const PREVIEW_RELIEF: f32 = 4.0;
const MAX_CRATER_OCTAVES: usize = 8;
const MAX_LAYERS: usize = 12;

/// Where world settings are read from and saved to.
pub struct WorldFiles {
    pub defaults: PathBuf,
    pub user: PathBuf,
}

impl WorldFiles {
    pub fn new(assets: &Path) -> Self {
        Self { defaults: assets.join(DEFAULT_WORLD_FILE), user: assets.join(USER_WORLD_FILE) }
    }

    /// Saved settings if present, otherwise the defaults; also returns the file used.
    pub fn load(&self) -> Result<(WorldConfig, &Path)> {
        let path = if self.user.is_file() { &self.user } else { &self.defaults };
        Ok((vi_core::assets::load_ron(path)?, path))
    }

    pub fn load_defaults(&self) -> Result<WorldConfig> {
        vi_core::assets::load_ron(&self.defaults)
    }

    pub fn save(&self, config: &WorldConfig) -> Result<()> {
        let pretty = ron::ser::PrettyConfig::new().depth_limit(3).struct_names(false);
        let text = ron::ser::to_string_pretty(config, pretty).context("serializing world settings")?;
        let header = "// Saved by the in-game world generator (F2). Delete this file to return to world.ron.\n";
        std::fs::write(&self.user, format!("{header}{text}\n")).with_context(|| format!("writing {}", self.user.display()))
    }
}

/// Shaded globe seen from the spawn direction.
struct PreviewImage {
    key: String,
    image: egui::ColorImage,
    /// Lowest and highest surface relative to the mean radius, metres.
    relief_m: (f32, f32),
}

struct Status {
    text: String,
    error: bool,
}

pub struct WorldGenPanel {
    pub open: bool,
    files: WorldFiles,
    materials: Arc<MaterialRegistry>,
    /// Settings being edited.
    draft: WorldConfig,
    /// Settings of the moon being played.
    current: WorldConfig,
    /// Settings as last saved or loaded from disk.
    saved: WorldConfig,
    status: Option<Status>,
    texture: Option<egui::TextureHandle>,
    relief_m: (f32, f32),
    shown_key: String,
    preview_job: Option<Receiver<PreviewImage>>,
    changed_at: Option<Instant>,
    generation: Option<(Receiver<Result<Game>>, Instant, WorldConfig)>,
    #[cfg(any(debug_assertions, test))]
    startup_scenario: Option<crate::args::Args>,
    #[cfg(any(debug_assertions, test))]
    scenario_progress: Arc<std::sync::atomic::AtomicU32>,
    /// Save root, `None` where saves are off.
    saves: Option<PathBuf>,
}

/// Terrain inputs of the preview; any change in them needs a new image.
fn preview_key(c: &WorldConfig) -> String {
    ron::to_string(&(c.seed, c.radius_voxels, &c.terrain, c.spawn_direction, &c.regolith.material)).unwrap_or_default()
}

fn linear_to_srgb(c: f32) -> u8 {
    (c.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8
}

fn render_preview(config: WorldConfig, color: [f32; 3]) -> PreviewImage {
    let radius = config.radius_voxels as f32;
    let seed = config.seed;
    let terrain = &config.terrain;
    let view = Vec3::from_array(config.spawn_direction).normalize_or(Vec3::Y);
    let right = Vec3::Z.cross(view).normalize_or(Vec3::X);
    let up = view.cross(right);
    let light = (view * 0.45 - right * 0.65 + up * 0.6).normalize();
    // One pixel of arc at the disc centre, radians.
    let delta = 2.0 / PREVIEW_SIZE as f32;
    let rows: Vec<(Vec<Color32>, f32, f32)> = (0..PREVIEW_SIZE)
        .into_par_iter()
        .map(|y| {
            let mut row = vec![Color32::TRANSPARENT; PREVIEW_SIZE];
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for (x, pixel) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) / PREVIEW_SIZE as f32 * 2.0 - 1.0;
                let v = 1.0 - (y as f32 + 0.5) / PREVIEW_SIZE as f32 * 2.0;
                let d2 = u * u + v * v;
                if d2 >= 1.0 {
                    continue;
                }
                let dir = (view * (1.0 - d2).sqrt() + right * u + up * v).normalize();
                let tangent_u = (right - dir * right.dot(dir)).normalize_or(right);
                let tangent_v = dir.cross(tangent_u);
                let h = vi_world::generator::surface_height(dir, radius, seed, terrain);
                let hu = vi_world::generator::surface_height((dir + tangent_u * delta).normalize(), radius, seed, terrain);
                let hv = vi_world::generator::surface_height((dir + tangent_v * delta).normalize(), radius, seed, terrain);
                lo = lo.min(h);
                hi = hi.max(h);
                let slope = PREVIEW_RELIEF / (radius * delta);
                let normal = (dir - tangent_u * (hu - h) * slope - tangent_v * (hv - h) * slope).normalize();
                let shade = 0.12 + 0.88 * normal.dot(light).max(0.0);
                let c = color.map(|c| linear_to_srgb(c * shade));
                *pixel = Color32::from_rgb(c[0], c[1], c[2]);
            }
            (row, lo, hi)
        })
        .collect();
    let mut pixels = Vec::with_capacity(PREVIEW_SIZE * PREVIEW_SIZE);
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for (row, l, h) in rows {
        pixels.extend(row);
        lo = lo.min(l);
        hi = hi.max(h);
    }
    PreviewImage {
        key: preview_key(&config),
        image: egui::ColorImage { size: [PREVIEW_SIZE, PREVIEW_SIZE], source_size: egui::vec2(PREVIEW_SIZE as f32, PREVIEW_SIZE as f32), pixels },
        relief_m: ((lo - radius) * WORLD_VOXEL_SIZE_M, (hi - radius) * WORLD_VOXEL_SIZE_M),
    }
}

/// Seed from the clock, for new default worlds and the dice button.
pub fn random_seed() -> u32 {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    vi_core::noise::hash3(glam::IVec3::new(nanos as i32, (nanos >> 32) as i32, 0x5eed), 0x9e37_79b9)
}

fn material_combo(ui: &mut egui::Ui, id: &str, materials: &MaterialRegistry, value: &mut String, granular: bool) -> bool {
    let current = materials.id(value).map_or(value.clone(), |m| materials.get(m).display_name.clone());
    let mut changed = false;
    egui::ComboBox::from_id_salt(id).selected_text(current).show_ui(ui, |ui| {
        for mat in materials.iter() {
            let fits = match mat.state {
                MaterialState::Granular => granular,
                MaterialState::Solid => !granular,
                _ => false,
            };
            if fits && !mat.invisible && ui.selectable_label(*value == mat.name, &mat.display_name).clicked() {
                *value = mat.name.clone();
                changed = true;
            }
        }
    });
    changed
}

fn slider(ui: &mut egui::Ui, label: &str, value: &mut f32, range: std::ops::RangeInclusive<f32>, hint: &str) -> bool {
    let response = ui.add(egui::Slider::new(value, range).text(label));
    if hint.is_empty() { response.changed() } else { response.on_hover_text(hint).changed() }
}

fn log_slider(ui: &mut egui::Ui, label: &str, value: &mut f32, range: std::ops::RangeInclusive<f32>, hint: &str) -> bool {
    ui.add(egui::Slider::new(value, range).logarithmic(true).text(label)).on_hover_text(hint).changed()
}

impl WorldGenPanel {
    pub fn has_saved_settings(&self) -> bool {
        self.files.user.is_file()
    }
    /// Persist the world that actually reached the screen, including its generator settings.
    pub fn persist_generated(&mut self, game: &mut Game, saver: &mut crate::save::AutoSaver) -> Result<()> {
        saver.save_now(game).context("saving the generated moon")?;
        self.files.save(&game.config).context("saving the generated moon's settings")?;
        self.saved = game.config.clone();
        Ok(())
    }

    /// `saves` is the save root; the first moon is loaded from there when its save fits.
    pub fn new(files: WorldFiles, materials: Arc<MaterialRegistry>, current: WorldConfig, saves: Option<PathBuf>) -> Self {
        let saved = files.load().map(|(c, _)| c).unwrap_or_else(|_| current.clone());
        Self {
            open: false,
            files,
            materials,
            draft: current.clone(),
            current,
            saved,
            status: None,
            texture: None,
            relief_m: (0.0, 0.0),
            shown_key: String::new(),
            preview_job: None,
            changed_at: Some(Instant::now()),
            generation: None,
            #[cfg(any(debug_assertions, test))]
            startup_scenario: None,
            #[cfg(any(debug_assertions, test))]
            scenario_progress: Arc::new(std::sync::atomic::AtomicU32::new(0)),
            saves,
        }
    }

    pub fn generating(&self) -> bool {
        self.generation.is_some()
    }

    pub fn generation_error(&self) -> Option<&str> {
        self.status.as_ref().filter(|s| s.error).map(|s| s.text.as_str())
    }

    /// A finished moon, ready to replace the one being played.
    pub fn take_generated(&mut self) -> Option<Game> {
        let (receiver, started, config) = self.generation.as_ref()?;
        let result = match receiver.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => Err(anyhow::anyhow!("world generation stopped unexpectedly")),
        };
        let seconds = started.elapsed().as_secs_f32();
        let config = config.clone();
        self.generation = None;
        match result {
            Ok(game) => {
                self.current = config;
                self.status = Some(Status { text: format!("New moon generated in {seconds:.1} s"), error: false });
                Some(game)
            }
            Err(e) => {
                log::error!("world preparation failed: {e:#}");
                self.status = Some(Status { text: format!("Generation failed: {e:#}"), error: true });
                None
            }
        }
    }

    /// Starts generating the moon described by the current settings without waiting for the
    /// panel; used at start-up while a stand-in moon is on screen.
    pub fn generate_now(&mut self) {
        self.draft = self.current.clone();
        #[cfg(any(debug_assertions, test))]
        if let Some(args) = self.startup_scenario.clone() {
            self.start_scenario_generation(args);
            return;
        }
        self.start_generation(true);
    }

    #[cfg(any(debug_assertions, test))]
    pub fn set_startup_scenario(&mut self, args: crate::args::Args) {
        self.startup_scenario = Some(args);
    }

    #[cfg(any(debug_assertions, test))]
    pub fn scenario_loading_status(&self) -> Option<String> {
        self.startup_scenario.as_ref()?;
        if let Some(status) = &self.status {
            if status.error { return Some(status.text.clone()); }
        }
        let stage = self.scenario_progress.load(std::sync::atomic::Ordering::Relaxed);
        let label = match stage {
            0..=9 => "Создаём планету",
            10..=24 => "Читаем исходные породы",
            25..=34 => "Рассчитываем разломы",
            35..=54 => "Готовим фрагменты и песок",
            _ => "Рассчитываем движение",
        };
        let seconds = self.generation.as_ref().map_or(0.0, |(_, t, _)| t.elapsed().as_secs_f32());
        Some(format!("{label}… {stage}% · {seconds:.0} с"))
    }

    #[cfg(any(debug_assertions, test))]
    fn start_scenario_generation(&mut self, args: crate::args::Args) {
        let config = self.draft.clone();
        let materials = self.materials.clone();
        let progress = self.scenario_progress.clone();
        let (sender, receiver) = mpsc::channel();
        let job = config.clone();
        let spawned = std::thread::Builder::new().name("scenario-preparation".into()).spawn(move || {
            let result = crate::background::run(|| -> Result<Game> {
                let mut game = Game::new(job, materials)?;
                let name = args.scenario.as_deref().context("missing startup scenario")?;
                crate::scenarios::run_with_progress(&mut game, name, args.ticks, args.scale, &progress)?;
                game.camera_override = None;
                Ok(game)
            });
            let _ = sender.send(result);
        });
        match spawned {
            Ok(_) => self.generation = Some((receiver, Instant::now(), config)),
            Err(e) => self.status = Some(Status { text: format!("Не удалось начать расчёт: {e}"), error: true }),
        }
    }

    /// `resume` loads the moon's save if one fits; a moon generated from the panel is new.
    fn start_generation(&mut self, resume: bool) {
        let config = self.draft.clone();
        let saves = self.saves.clone().filter(|_| resume);
        let materials = self.materials.clone();
        let (sender, receiver) = mpsc::channel();
        let job = config.clone();
        let spawned = std::thread::Builder::new().name("world-generation".into()).spawn(move || {
            let _ = sender.send(crate::background::run(|| -> anyhow::Result<Game> {
                crate::save::new_or_loaded(job, materials, saves.as_deref())
            }));
        });
        match spawned {
            Ok(_) => self.generation = Some((receiver, Instant::now(), config)),
            Err(e) => self.status = Some(Status { text: format!("Cannot start generation: {e}"), error: true }),
        }
    }

    fn update_preview(&mut self, ctx: &egui::Context) {
        if let Some(job) = &self.preview_job {
            match job.try_recv() {
                Ok(image) => {
                    self.shown_key = image.key;
                    self.relief_m = image.relief_m;
                    match &mut self.texture {
                        Some(texture) => texture.set(image.image, egui::TextureOptions::LINEAR),
                        None => self.texture = Some(ctx.load_texture("world-preview", image.image, egui::TextureOptions::LINEAR)),
                    }
                    self.preview_job = None;
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => self.preview_job = None,
            }
        }
        let quiet = self.changed_at.is_none_or(|t| t.elapsed() >= PREVIEW_DEBOUNCE);
        if self.preview_job.is_none() && quiet && preview_key(&self.draft) != self.shown_key {
            let config = self.draft.clone();
            let color = self.materials.id(&config.regolith.material).map_or([0.5; 3], |m| self.materials.get(m).color);
            let (sender, receiver) = mpsc::channel();
            std::thread::spawn(move || {
                let _ = sender.send(crate::background::run(|| render_preview(config, color)));
            });
            self.preview_job = Some(receiver);
        }
        if self.preview_job.is_some() || !quiet {
            ctx.request_repaint();
        }
    }

    pub fn draw(&mut self, ctx: &egui::Context) {
        if !self.open {
            return;
        }
        self.update_preview(ctx);
        let mut open = self.open;
        let mut changed = false;
        egui::Window::new("World generator")
            .open(&mut open)
            .default_pos([ctx.screen_rect().right() - 440.0, 60.0])
            .default_width(420.0)
            .resizable(true)
            .show(ctx, |ui| {
                self.preview_ui(ui);
                ui.separator();
                egui::ScrollArea::vertical().max_height(ctx.screen_rect().height() - 480.0).show(ui, |ui| {
                    changed |= self.settings_ui(ui);
                });
                ui.separator();
                self.actions_ui(ui);
            });
        self.open = open;
        if changed {
            self.changed_at = Some(Instant::now());
        }
    }

    fn preview_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let size = egui::vec2(PREVIEW_SIZE as f32 * 0.75, PREVIEW_SIZE as f32 * 0.75);
            match &self.texture {
                Some(texture) => {
                    ui.add(egui::Image::new((texture.id(), size))).on_hover_text("Surface seen from the spawn point (relief ×4)");
                }
                None => {
                    ui.allocate_ui(size, |ui| ui.spinner());
                }
            }
            let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
            self.cross_section(ui, rect);
        });
        let r = self.draft.radius_voxels as f32 * WORLD_VOXEL_SIZE_M;
        let mut line = format!("Radius {r:.0} m   relief {:+.1}…{:+.1} m", self.relief_m.0, self.relief_m.1);
        if self.preview_job.is_some() || preview_key(&self.draft) != self.shown_key {
            line += "   (updating)";
        }
        ui.label(RichText::new(line).weak());
    }

    /// Layers to scale; the regolith blanket is drawn at least two pixels thick.
    fn cross_section(&self, ui: &egui::Ui, rect: egui::Rect) {
        let painter = ui.painter_at(rect);
        let centre = rect.center();
        let radius = rect.width().min(rect.height()) * 0.48;
        let color = |name: &str| {
            let c = self.materials.id(name).map_or([0.3; 3], |m| self.materials.get(m).color);
            Color32::from_rgb(linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2]))
        };
        let d = &self.draft;
        painter.circle_filled(centre, radius, color(&d.regolith.material));
        let blanket = (d.voxels(d.regolith.thickness_m) / d.radius_voxels as f32 * radius).max(2.0);
        let mut layers: Vec<&LayerConfig> = d.layers.iter().collect();
        layers.sort_by(|a, b| b.top.total_cmp(&a.top));
        for layer in layers {
            let r = (layer.top.min(1.0) * radius).min(radius - blanket);
            painter.circle_filled(centre, r.max(0.0), color(&layer.material));
        }
        painter.circle_filled(centre, d.core.radius.min(1.0) * radius, color(&d.core.material));
        painter.text(rect.left_top(), egui::Align2::LEFT_TOP, "cross-section", egui::FontId::proportional(11.0), Color32::from_white_alpha(160));
    }

    fn settings_ui(&mut self, ui: &mut egui::Ui) -> bool {
        let materials = self.materials.clone();
        let d = &mut self.draft;
        let mut changed = false;

        egui::CollapsingHeader::new("Size and seed").default_open(true).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Seed");
                changed |= ui.add(egui::DragValue::new(&mut d.seed)).changed();
                if ui.button("🎲 Random").clicked() {
                    d.seed = random_seed();
                    changed = true;
                }
            });
            let metres = |v: u32| v as f32 * WORLD_VOXEL_SIZE_M;
            changed |= ui
                .add(egui::Slider::new(&mut d.radius_voxels, 512..=16384).logarithmic(true).text("radius, voxels"))
                .on_hover_text("Mean surface radius. Generation time and memory grow with the surface area.")
                .changed();
            ui.label(RichText::new(format!("= {:.0} m radius, moon {:.0} m across", metres(d.radius_voxels), 2.0 * metres(d.radius_voxels))).weak());
            changed |= ui
                .add(egui::Slider::new(&mut d.margin_voxels, 256..=8192).logarithmic(true).text("build airspace, voxels"))
                .on_hover_text("How far the world box extends above the mean surface: the build limit.")
                .changed();
            ui.label(RichText::new(format!("= {:.0} m above the surface", metres(d.margin_voxels))).weak());
            let mut auto = d.heightmap_resolution.is_none();
            ui.horizontal(|ui| {
                if ui.checkbox(&mut auto, "height map = radius").changed() {
                    d.heightmap_resolution = if auto { None } else { Some(2048) };
                    changed = true;
                }
                if let Some(res) = &mut d.heightmap_resolution {
                    changed |= ui.add(egui::Slider::new(res, 64..=4096).logarithmic(true).text("cube face, px")).changed();
                }
            });
        });

        egui::CollapsingHeader::new("Terrain").default_open(true).show(ui, |ui| {
            let t = &mut d.terrain;
            changed |= slider(ui, "hills height", &mut t.hills_amplitude, 0.0..=0.03, "Rolling hills amplitude, fraction of the radius");
            changed |= log_slider(ui, "hills size", &mut t.hills_scale, 0.02..=1.0, "Rolling hills feature size, fraction of the radius");
            changed |= slider(ui, "plateau height", &mut t.mesa_height, 0.0..=0.03, "Flat-topped plateaus, fraction of the radius");
            changed |= log_slider(ui, "plateau size", &mut t.mesa_scale, 0.02..=0.5, "Plateau feature size, fraction of the radius");
            ui.label(RichText::new("Mountains").strong());
            changed |= slider(ui, "height", &mut t.mountain_height, 0.0..=0.15, "Peak height, fraction of the radius");
            changed |= log_slider(ui, "size", &mut t.mountain_scale, 0.05..=0.6, "Massif size, fraction of the radius");
            changed |= slider(ui, "coverage", &mut t.mountain_coverage, 0.0..=1.0, "Share of the surface covered by mountain belts");
            let mut steps = t.mountain_erosion as f32;
            if slider(ui, "weathering", &mut steps, 0.0..=200.0, "Steps of slope-driven weathering applied to the mountain noise") {
                t.mountain_erosion = steps as u32;
                changed = true;
            }
            changed |= slider(ui, "spawn crater size", &mut t.spawn_crater_radius, 0.0..=0.3, "Radius of the crater cut exactly at the spawn point, fraction of the moon radius; 0 = none");
            changed |= slider(ui, "spawn crater depth, m", &mut t.spawn_crater_depth_m, 0.0..=20.0, "Depth of the spawn crater floor below the surrounding ground");
            changed |= slider(ui, "layer uplift", &mut t.mountain_uplift, 0.0..=1.0, "How much of a mountain's height the rock layers beneath it rise");
            changed |= slider(ui, "regolith max slope", &mut t.max_slope, 0.0..=1.5, "Steepest slope (rise/run) regolith covers; it thins from half of this and leaves bare rock above, so loose grains do not slide after generation. 0 = every slope");
            ui.label(RichText::new("Craters, largest first").strong());
            let mut remove = None;
            for (i, octave) in t.craters.iter_mut().enumerate() {
                ui.push_id(i, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(format!("#{}", i + 1));
                        changed |= ui.add(egui::DragValue::new(&mut octave.cell).range(0.004..=0.8).speed(0.002).prefix("cell ")).on_hover_text("Scatter cell, fraction of the radius; craters are 25–50% of it").changed();
                        changed |= ui.add(egui::DragValue::new(&mut octave.depth_ratio).range(0.0..=0.8).speed(0.005).prefix("depth ")).on_hover_text("Bowl depth over crater radius").changed();
                        changed |= ui.add(egui::DragValue::new(&mut octave.probability).range(0.0..=1.0).speed(0.005).prefix("chance ")).on_hover_text("Chance that a cell holds a crater").changed();
                        if ui.small_button("✕").clicked() {
                            remove = Some(i);
                        }
                    });
                });
            }
            if let Some(i) = remove {
                t.craters.remove(i);
                changed = true;
            }
            if t.craters.len() < MAX_CRATER_OCTAVES && ui.small_button("+ crater size").clicked() {
                let cell = t.craters.last().map_or(0.3, |o| o.cell * 0.4);
                t.craters.push(CraterOctave { cell, depth_ratio: 0.3, probability: 0.5 });
                changed = true;
            }
        });

        egui::CollapsingHeader::new("Regolith and layers").default_open(false).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Regolith");
                changed |= material_combo(ui, "regolith", &materials, &mut d.regolith.material, true);
            });
            changed |= slider(ui, "thickness, m", &mut d.regolith.thickness_m, 0.0..=10.0, "Mean loose-layer thickness");
            changed |= slider(ui, "variation, m", &mut d.regolith.thickness_variation_m, 0.0..=5.0, "Thickness variation amplitude");
            ui.label(RichText::new("Rock layers: where each starts, as a fraction of the radius").strong());
            let mut remove = None;
            // The generator needs at least one rock layer.
            let removable = d.layers.len() > 1;
            for (i, layer) in d.layers.iter_mut().enumerate() {
                ui.push_id(i, |ui| {
                    ui.horizontal(|ui| {
                        changed |= material_combo(ui, "layer", &materials, &mut layer.material, false);
                        changed |= ui.add(egui::Slider::new(&mut layer.top, 0.0..=2.0).text("top")).changed();
                        if removable && ui.small_button("✕").clicked() {
                            remove = Some(i);
                        }
                    });
                });
            }
            if let Some(i) = remove {
                d.layers.remove(i);
                changed = true;
            }
            if d.layers.len() < MAX_LAYERS && ui.small_button("+ layer").clicked() {
                let top = d.layers.iter().map(|l| l.top).fold(1.0f32, f32::min) * 0.8;
                let material = d.layers.last().map_or_else(|| "basalt".to_string(), |l| l.material.clone());
                d.layers.push(LayerConfig { material, top });
                changed = true;
            }
            ui.label(RichText::new("Core").strong());
            ui.horizontal(|ui| {
                ui.label("material");
                changed |= material_combo(ui, "core", &materials, &mut d.core.material, false);
            });
            changed |= slider(ui, "radius", &mut d.core.radius, 0.0..=0.6, "Core radius, fraction of the moon radius");
            changed |= slider(ui, "hole cell, m", &mut d.core.hole_cell_m, 0.5..=20.0, "Cheese hole grid cell");
            changed |= slider(ui, "hole chance", &mut d.core.hole_probability, 0.0..=1.0, "Chance that a hole cell contains a bubble");
        });

        egui::CollapsingHeader::new("Spawn and physics").default_open(false).show(ui, |ui| {
            let dir = Vec3::from_array(d.spawn_direction).normalize_or(Vec3::Y);
            let mut lat = dir.y.clamp(-1.0, 1.0).asin().to_degrees();
            let mut lon = dir.x.atan2(dir.z).to_degrees();
            let a = ui.add(egui::Slider::new(&mut lat, -90.0..=90.0).text("spawn latitude, °")).on_hover_text("Near a pole of the voxel grid the ground lies flat; near ±45° every voxel is a step");
            let b = ui.add(egui::Slider::new(&mut lon, -180.0..=180.0).text("spawn longitude, °"));
            if a.changed() || b.changed() {
                let (lat, lon) = (lat.to_radians(), lon.to_radians());
                d.spawn_direction = [lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()];
                changed = true;
            }
            let p = &mut d.physics;
            changed |= slider(ui, "surface gravity, m/s²", &mut p.surface_gravity, 0.1..=10.0, "Gravity of the intact moon at its mean surface");
            let mut days = p.orbit_period_s / 86_400.0;
            if log_slider(ui, "orbit, days", &mut days, 0.1..=100.0, "Orbital period; the intact moon spins once per orbit") {
                p.orbit_period_s = days * 86_400.0;
                changed = true;
            }
            changed |= log_slider(ui, "sky clock ×", &mut p.time_scale, 1.0..=100_000.0, "Speeds up spin and orbit to watch the sky drift");
            changed |= slider(ui, "full flow gravity", &mut p.flow_gravity_fraction, 0.0..=1.0, "Fraction of surface gravity above which rubble flows at full speed");
            changed |= slider(ui, "float gravity", &mut p.float_gravity_fraction, 0.0..=0.5, "Below this fraction rubble hangs in place");
            if p.float_gravity_fraction > p.flow_gravity_fraction {
                p.float_gravity_fraction = p.flow_gravity_fraction;
            }
        });
        changed
    }

    fn actions_ui(&mut self, ui: &mut egui::Ui) {
        let generating = self.generation.is_some();
        ui.horizontal(|ui| {
            let label = if self.draft == self.current { "Regenerate moon" } else { "Generate moon" };
            if ui
                .add_enabled(!generating, egui::Button::new(RichText::new(label).strong()))
                .on_hover_text("Replaces the current moon, its machines and your progress")
                .clicked()
            {
                self.start_generation(false);
            }
            if ui.add_enabled(self.draft != self.saved, egui::Button::new("Save settings")).clicked() {
                match self.files.save(&self.draft) {
                    Ok(()) => {
                        self.saved = self.draft.clone();
                        self.status = Some(Status { text: format!("Saved to {}; used at the next start", self.files.user.display()), error: false });
                    }
                    Err(e) => self.status = Some(Status { text: format!("Save failed: {e:#}"), error: true }),
                }
            }
            if ui.add_enabled(self.draft != self.current, egui::Button::new("Undo edits")).on_hover_text("Back to the settings of the moon being played").clicked() {
                self.draft = self.current.clone();
                self.changed_at = Some(Instant::now());
            }
            if ui.button("Defaults").on_hover_text("Load world.ron (saved settings stay until you save again)").clicked() {
                match self.files.load_defaults() {
                    Ok(mut defaults) => {
                        defaults.seed = random_seed();
                        self.draft = defaults;
                        self.changed_at = Some(Instant::now());
                    }
                    Err(e) => self.status = Some(Status { text: format!("Cannot read defaults: {e:#}"), error: true }),
                }
            }
        });
        if let Some((_, started, _)) = &self.generation {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(format!("Generating… {:.0} s (you can keep playing)", started.elapsed().as_secs_f32()));
            });
            ui.ctx().request_repaint();
        } else if self.draft != self.current {
            ui.label(RichText::new("Edited settings take effect when the moon is generated").weak());
        }
        if let Some(status) = &self.status {
            let color = if status.error { Color32::from_rgb(255, 120, 100) } else { Color32::from_rgb(150, 220, 150) };
            ui.label(RichText::new(&status.text).color(color));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assets() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets")
    }

    #[test]
    fn saved_settings_load_back_unchanged_and_win_over_defaults() {
        let dir = std::env::temp_dir().join(format!("vi-worldgen-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(assets().join(DEFAULT_WORLD_FILE), dir.join(DEFAULT_WORLD_FILE)).unwrap();
        let files = WorldFiles::new(&dir);
        let mut config = files.load_defaults().unwrap();
        config.seed = 4242;
        config.terrain.craters.pop();
        config.heightmap_resolution = None;
        files.save(&config).unwrap();
        let (loaded, source) = files.load().unwrap();
        assert_eq!(source, files.user.as_path());
        assert_eq!(loaded, config);
        std::fs::remove_dir_all(&dir).unwrap();
    }


    #[test]
    fn default_moon_starts_on_the_pad_inside_the_spawn_crater() {
        let materials = vi_world::test_util::load_materials();
        let config = WorldFiles::new(&assets()).load_defaults().unwrap();
        let mut game = Game::new(config.clone(), materials).unwrap();
        game.install_launch_site();
        let (origin, _) = game.machines.rocket_placement().expect("the launch pad must fit in the crater");
        let center = game.world.center();
        let ground = |p: Vec3| game.world.generator().surface_radius(p - center);
        let pad = (origin - center).length();
        let floor = ground(game.spawn.feet);
        let rim = game.world.generator().radius();
        assert!((pad - floor).abs() < 8.0, "pad at {pad}, crater floor at {floor}");
        let depth_m = (rim - floor) * vi_core::units::WORLD_VOXEL_SIZE_M;
        assert!((depth_m - 3.0).abs() < 0.5, "crater floor {depth_m} m below the mean surface");
    }
    #[test]
    fn generated_moon_replaces_old_save_and_is_selected_on_restart() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target").join(format!("vi-generated-moon-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(assets().join(DEFAULT_WORLD_FILE), dir.join(DEFAULT_WORLD_FILE)).unwrap();
        let files = WorldFiles::new(&dir);
        let materials = vi_world::test_util::load_materials();
        let mut old_config = vi_world::test_util::load_config(640);
        old_config.seed = 4242;
        let mut old = Game::new(old_config.clone(), materials.clone()).unwrap();
        old.time = 12.0;
        let mut saver = crate::save::AutoSaver::new(dir.join("saves"));
        saver.save_now(&mut old).unwrap();

        let mut config = old_config.clone();
        config.terrain.craters.pop();
        let mut generated = Game::new(config.clone(), materials.clone()).unwrap();
        generated.time = 42.0;
        let mut panel = WorldGenPanel::new(files, materials.clone(), old_config, Some(dir.join("saves")));
        panel.persist_generated(&mut generated, &mut saver).unwrap();

        let (selected, _) = panel.files.load().unwrap();
        assert_eq!(selected, config);
        let restored = crate::save::new_or_loaded(selected, materials, Some(&dir.join("saves"))).unwrap();
        assert_eq!(restored.time, 42.0, "the old save with the same seed must not return");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn preview_shades_a_disc_and_reports_relief() {
        let mut config: WorldConfig = vi_core::assets::load_ron(&assets().join(DEFAULT_WORLD_FILE)).unwrap();
        config.radius_voxels = 1024;
        let preview = render_preview(config, [0.5; 3]);
        let lit = preview.image.pixels.iter().filter(|p| p.a() > 0).count();
        let disc = std::f32::consts::FRAC_PI_4 * (PREVIEW_SIZE * PREVIEW_SIZE) as f32;
        assert!((lit as f32 - disc).abs() < disc * 0.02, "{lit} pixels lit");
        assert!(preview.relief_m.0 < 0.0 && preview.relief_m.1 > 0.0, "relief {:?}", preview.relief_m);
    }

    #[test]
    fn panel_draws_and_builds_its_preview_without_a_window() {
        let materials = Arc::new(MaterialRegistry::load(&assets().join("materials.ron")).unwrap());
        let mut config: WorldConfig = vi_core::assets::load_ron(&assets().join(DEFAULT_WORLD_FILE)).unwrap();
        config.radius_voxels = 1024;
        let mut panel = WorldGenPanel::new(WorldFiles::new(&assets()), materials, config, None);
        panel.open = true;
        let ctx = egui::Context::default();
        let deadline = Instant::now() + Duration::from_secs(20);
        while panel.texture.is_none() && Instant::now() < deadline {
            let _ = ctx.run(egui::RawInput::default(), |ctx| panel.draw(ctx));
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(panel.texture.is_some(), "preview never arrived");
        assert_eq!(panel.shown_key, preview_key(&panel.draft));
    }
}
