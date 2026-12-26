//! World generator panel (F2): edit the moon's settings, preview the surface and the geology,
//! build a new moon from them. The new-game menu exposes the seed and radius.
//!
//! Defaults come from WorldConfig::default(); each world.sav stores its complete configuration.

use std::path::PathBuf;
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

/// Preview edge, pixels.
const PREVIEW_SIZE: usize = 256;
/// Quiet time after the last slider change before the preview is rebuilt.
const PREVIEW_DEBOUNCE: Duration = Duration::from_millis(150);
/// Relief exaggeration in the preview; real hills are a fraction of a percent of the radius.
const PREVIEW_RELIEF: f32 = 4.0;
const MAX_CRATER_OCTAVES: usize = 8;
const MAX_LAYERS: usize = 12;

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
    materials: Arc<MaterialRegistry>,
    /// Settings being edited.
    draft: WorldConfig,
    /// Settings of the moon being played.
    current: WorldConfig,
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
    /// Geological cut through the spawn point, built by the real generator in the background.
    section: Option<egui::TextureHandle>,
    section_key: String,
    section_job: Option<Receiver<Option<SectionImage>>>,
}

/// Cut through the moon centre and the spawn point, one colour per pixel.
struct SectionImage {
    key: String,
    image: egui::ColorImage,
}

/// Section edge, pixels.
const SECTION_SIZE: usize = 192;

/// Terrain inputs of the preview; any change in them needs a new image.
fn preview_key(c: &WorldConfig) -> String {
    ron::to_string(&(c.seed, c.radius_voxels, &c.terrain, c.spawn_direction, &c.regolith.material)).unwrap_or_default()
}

fn linear_to_srgb(c: f32) -> u8 {
    (c.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8
}

fn render_preview(config: WorldConfig, color: [f32; 3]) -> PreviewImage {
    let radius = config.radius_voxels as f32;
    let spawn = vi_world::generator::select_spawn_direction(&config);
    let view = spawn.normalize_or(Vec3::Y);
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
                let h = vi_world::generator::surface_height(dir, &config, spawn);
                let hu = vi_world::generator::surface_height((dir + tangent_u * delta).normalize(), &config, spawn);
                let hv = vi_world::generator::surface_height((dir + tangent_v * delta).normalize(), &config, spawn);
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

/// Every setting shapes the geology, so the whole configuration is the key.
fn section_key(c: &WorldConfig) -> String {
    ron::to_string(c).unwrap_or_default()
}

/// Cuts the moon through its centre and the spawn point with the real generator. Thin features
/// (sand, ice, tunnels) would vanish between pixel centres, so each pixel takes four samples
/// and keeps the most telling one: cave air, then ice, then ore, then sand, then rock.
fn render_section(config: WorldConfig, materials: Arc<MaterialRegistry>) -> Option<SectionImage> {
    let generator = match vi_world::Generator::new(&config, &materials) {
        Ok(g) => g,
        Err(e) => {
            log::warn!("geology preview failed: {e:#}");
            return None;
        }
    };
    let up = generator.spawn_direction().normalize_or(Vec3::Y);
    let right = up.cross(if up.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }).normalize();
    let radius = generator.radius();
    let span = radius * 2.1 / SECTION_SIZE as f32;
    let centre = generator.center();
    let ice = materials.id("ice");
    let sand = materials.id(&config.regolith.material);
    let ores: Vec<_> = ["ilmenite_ore", "olivine_ore", "chromite_ore", "meteoritic_iron", "kreep_ore"].iter().filter_map(|n| materials.id(n)).collect();
    let colour = |m: vi_core::MaterialId| {
        let c = materials.get(m).color;
        Color32::from_rgb(linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2]))
    };
    let half = SECTION_SIZE as f32 / 2.0;
    let rows: Vec<Vec<Color32>> = (0..SECTION_SIZE)
        .into_par_iter()
        .map(|y| {
            (0..SECTION_SIZE)
                .map(|x| {
                    // Rank of what a sample shows; higher wins.
                    let mut best: (u8, Color32) = (0, Color32::TRANSPARENT);
                    for (sx, sy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                        let v = (right * (x as f32 + sx - half) + up * (half - y as f32 - sy)) * span;
                        let Some(dir) = v.try_normalize() else { continue };
                        let surface = generator.surface_radius(dir);
                        let r = v.length();
                        let sample = if r > surface {
                            // Space; a pixel the surface crosses shows the sand blanket.
                            if r - surface < span { sand.map(|m| (3, colour(m))) } else { None }
                        } else {
                            let m = generator.voxel((centre + v).floor().as_ivec3());
                            Some(if m == vi_core::AIR {
                                (6, Color32::from_rgb(12, 12, 14))
                            } else if Some(m) == ice {
                                (5, colour(m))
                            } else if ores.contains(&m) {
                                (4, colour(m))
                            } else if Some(m) == sand {
                                (3, colour(m))
                            } else {
                                (1, colour(m))
                            })
                        };
                        if let Some(sample) = sample {
                            if sample.0 > best.0 {
                                best = sample;
                            }
                        }
                    }
                    best.1
                })
                .collect()
        })
        .collect();
    Some(SectionImage {
        key: section_key(&config),
        image: egui::ColorImage {
            size: [SECTION_SIZE, SECTION_SIZE],
            source_size: egui::vec2(SECTION_SIZE as f32, SECTION_SIZE as f32),
            pixels: rows.concat(),
        },
    })
}

/// Seed from the clock, for new default worlds and the dice button.
pub fn random_seed() -> u32 {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    vi_core::noise::hash3(glam::IVec3::new(nanos as i32, (nanos >> 32) as i32, 0x5eed), 0x9e37_79b9)
}

fn material_combo(ui: &mut egui::Ui, id: &str, materials: &MaterialRegistry, value: &mut String, granular: bool) -> bool {
    let current = materials.display_name_for_key(value).to_owned();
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

/// Height map edge that keeps about three voxels per texel, as new worlds use.
pub fn heightmap_for_radius(radius_voxels: u32) -> u32 {
    (radius_voxels / 3).clamp(64, 1365)
}

/// Standard new-world settings for a given seed.
pub fn config_for_seed(seed: u32) -> WorldConfig {
    WorldConfig {
        seed,
        ..WorldConfig::default()
    }
}

impl WorldGenPanel {
    pub fn current_config(&self) -> WorldConfig {
        self.current.clone()
    }
    pub fn set_current(&mut self, config: WorldConfig) {
        self.current = config.clone();
        self.draft = config;
        self.open = false;
    }
    /// Persist the world that actually reached the screen, including its generator settings.
    pub fn persist_generated(&mut self, game: &mut Game, saver: &mut crate::save::AutoSaver) -> Result<()> {
        saver.save_now(game).context("saving the generated moon")?;
        Ok(())
    }

    /// `saves` is the save root; the first moon is loaded from there when its save fits.
    pub fn new(
        materials: Arc<MaterialRegistry>, current: WorldConfig, saves: Option<PathBuf>) -> Self {
        Self {
            open: false,
            materials,
            draft: current.clone(),
            current,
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
            section: None,
            section_key: String::new(),
            section_job: None,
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
        let (receiver, started, _config) = self.generation.as_ref()?;
        let result = match receiver.try_recv() {
            Ok(result) => result,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => Err(anyhow::anyhow!("world generation stopped unexpectedly")),
        };
        let seconds = started.elapsed().as_secs_f32();
        self.generation = None;
        match result {
            Ok(game) => {
                self.current = game.config.clone();
                self.status = Some(Status { text: format!("Новая Луна создана за {seconds:.1} с"), error: false });
                Some(game)
            }
            Err(e) => {
                log::error!("world preparation failed: {e:#}");
                self.status = Some(Status { text: format!("Ошибка генерации: {e:#}"), error: true });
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
            Err(e) => self.status = Some(Status { text: format!("Не удалось начать генерацию: {e}"), error: true }),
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
        if let Some(job) = &self.section_job {
            match job.try_recv() {
                Ok(Some(image)) => {
                    self.section_key = image.key;
                    match &mut self.section {
                        Some(texture) => texture.set(image.image, egui::TextureOptions::NEAREST),
                        None => self.section = Some(ctx.load_texture("world-section", image.image, egui::TextureOptions::NEAREST)),
                    }
                    self.section_job = None;
                }
                Ok(None) | Err(TryRecvError::Disconnected) => {
                    // A failed cut is not retried until the settings change again.
                    self.section_key = section_key(&self.draft);
                    self.section_job = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        // The cut costs a whole generator; it waits for the surface preview and quiet sliders.
        if self.section_job.is_none() && self.preview_job.is_none() && quiet && section_key(&self.draft) != self.section_key {
            let (config, materials) = (self.draft.clone(), self.materials.clone());
            let (sender, receiver) = mpsc::channel();
            std::thread::spawn(move || {
                let _ = sender.send(crate::background::run(|| render_section(config, materials)));
            });
            self.section_job = Some(receiver);
        }
        if self.preview_job.is_some() || self.section_job.is_some() || !quiet {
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
        egui::Window::new("Генератор мира")
            .open(&mut open)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .default_width(420.0)
            .resizable(true)
            .show(ctx, |ui| {
                self.preview_ui(ui);
                ui.separator();
                egui::ScrollArea::vertical().max_height((ctx.content_rect().height() - 480.0).max(160.0)).show(ui, |ui| {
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
                    ui.add(egui::Image::new((texture.id(), size))).on_hover_text("Поверхность от точки высадки, рельеф ×4");
                }
                None => {
                    ui.allocate_ui(size, |ui| ui.spinner());
                }
            }
            let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
            self.cross_section(ui, rect);
        });
        let r = self.draft.radius_voxels as f32 * WORLD_VOXEL_SIZE_M;
        let mut line = format!("Радиус {r:.0} м · рельеф {:+.1}…{:+.1} м", self.relief_m.0, self.relief_m.1);
        if self.preview_job.is_some() || preview_key(&self.draft) != self.shown_key {
            line += " · обновляется";
        }
        ui.label(RichText::new(line).weak());
    }

    /// The generated cut when it is ready, schematic rings meanwhile.
    fn cross_section(&self, ui: &egui::Ui, rect: egui::Rect) {
        let painter = ui.painter_at(rect);
        let stale = section_key(&self.draft) != self.section_key;
        if let Some(texture) = &self.section {
            let tint = if stale { Color32::from_white_alpha(140) } else { Color32::WHITE };
            let side = rect.width().min(rect.height());
            let square = egui::Rect::from_center_size(rect.center(), egui::vec2(side, side));
            painter.image(texture.id(), square, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), tint);
        } else {
            self.schematic_section(&painter, rect);
        }
        let label = if stale { "геологический разрез · обновляется" } else { "геологический разрез" };
        painter.text(rect.left_top(), egui::Align2::LEFT_TOP, label, egui::FontId::proportional(11.0), Color32::from_white_alpha(160));
        ui.interact(rect, ui.id().with("section"), egui::Sense::hover())
            .on_hover_text(format!("Срез через центр и точку высадки: слои, пещеры (тёмные), {} и руды", self.materials.display_name_for_key("ice")));
    }

    /// Layers to scale; the regolith blanket is drawn at least two pixels thick.
    fn schematic_section(&self, painter: &egui::Painter, rect: egui::Rect) {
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
    }

    fn settings_ui(&mut self, ui: &mut egui::Ui) -> bool {
        let materials = self.materials.clone();
        let d = &mut self.draft;
        let mut changed = false;
        let metres = |v: u32| v as f32 * WORLD_VOXEL_SIZE_M;

        egui::CollapsingHeader::new("Размер и seed").default_open(true).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Seed");
                changed |= ui.add(egui::DragValue::new(&mut d.seed)).changed();
                if ui.button("🎲 Случайный").clicked() {
                    d.seed = random_seed();
                    changed = true;
                }
            });
            let radius = ui
                .add(egui::Slider::new(&mut d.radius_voxels, 512..=16384).logarithmic(true).text("радиус, воксели"))
                .on_hover_text("Средний радиус поверхности. Время генерации и память растут с площадью поверхности; рельеф, слои и пещеры масштабируются вместе с радиусом.");
            if radius.changed() {
                if d.heightmap_resolution.is_some() {
                    d.heightmap_resolution = Some(heightmap_for_radius(d.radius_voxels));
                }
                changed = true;
            }
            ui.label(RichText::new(format!("= радиус {:.0} м, Луна {:.0} м в поперечнике", metres(d.radius_voxels), 2.0 * metres(d.radius_voxels))).weak());
            if d.radius_voxels > 5000 {
                ui.label(RichText::new("Большой радиус: генерация и подгрузка регионов потребуют больше процессорного времени и памяти.").color(Color32::from_rgb(245, 190, 92)));
            }
            changed |= ui
                .add(egui::Slider::new(&mut d.margin_voxels, 256..=8192).logarithmic(true).text("высота стройки, воксели"))
                .on_hover_text("Насколько мир простирается над средней поверхностью: предел строительства.")
                .changed();
            ui.label(RichText::new(format!("= {:.0} м над поверхностью", metres(d.margin_voxels))).weak());
            let mut auto = d.heightmap_resolution.is_none();
            ui.horizontal(|ui| {
                if ui.checkbox(&mut auto, "карта высот = радиус").changed() {
                    d.heightmap_resolution = if auto { None } else { Some(heightmap_for_radius(d.radius_voxels)) };
                    changed = true;
                }
                if let Some(res) = &mut d.heightmap_resolution {
                    changed |= ui.add(egui::Slider::new(res, 64..=4096).logarithmic(true).text("грань куба, px")).changed();
                }
            });
        });

        egui::CollapsingHeader::new("Рельеф").default_open(false).show(ui, |ui| {
            let surface = materials.display_name_for_key(&d.regolith.material);
            let t = &mut d.terrain;
            changed |= slider(ui, "высота холмов", &mut t.hills_amplitude, 0.0..=0.03, "Амплитуда холмов, доля радиуса");
            changed |= log_slider(ui, "размер холмов", &mut t.hills_scale, 0.02..=1.0, "Размер холмов, доля радиуса");
            changed |= slider(ui, "высота плато", &mut t.mesa_height, 0.0..=0.03, "Плато с плоскими вершинами, доля радиуса");
            changed |= log_slider(ui, "размер плато", &mut t.mesa_scale, 0.02..=0.5, "Размер плато, доля радиуса");
            ui.label(RichText::new("Горы").strong());
            changed |= slider(ui, "высота", &mut t.mountain_height, 0.0..=0.15, "Высота пиков, доля радиуса");
            changed |= log_slider(ui, "размер", &mut t.mountain_scale, 0.05..=0.6, "Размер массивов, доля радиуса");
            changed |= slider(ui, "покрытие", &mut t.mountain_coverage, 0.0..=1.0, "Доля поверхности под горными поясами");
            let mut steps = t.mountain_erosion as f32;
            if slider(ui, "выветривание", &mut steps, 0.0..=200.0, "Шаги выветривания склонов, применяемые к горному шуму") {
                t.mountain_erosion = steps as u32;
                changed = true;
            }
            changed |= slider(ui, "радиус стартового кратера, м", &mut t.spawn_crater_radius_m, 0.0..=60.0, "Кратер у точки высадки; 0 — без кратера");
            changed |= slider(ui, "глубина стартового кратера, м", &mut t.spawn_crater_depth_m, 0.0..=20.0, "Глубина дна стартового кратера относительно окрестностей");
            changed |= slider(ui, "подъём слоёв", &mut t.mountain_uplift, 0.0..=1.0, "Какую часть высоты горы повторяют слои пород под ней");
            changed |= slider(ui, &format!("уклон слоя {surface}"), &mut t.max_slope, 0.0..=1.5, &format!("Самый крутой склон (подъём/пролёт), который покрывает {surface}; круче остаётся голая порода. 0 — любой склон"));
            ui.label(RichText::new("Кратеры, от крупных к мелким").strong());
            let mut remove = None;
            for (i, octave) in t.craters.iter_mut().enumerate() {
                ui.push_id(i, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(format!("#{}", i + 1));
                        changed |= ui.add(egui::DragValue::new(&mut octave.cell).range(0.004..=0.8).speed(0.002).prefix("ячейка ")).on_hover_text("Ячейка разброса, доля радиуса; кратеры занимают 25–50% её").changed();
                        changed |= ui.add(egui::DragValue::new(&mut octave.depth_ratio).range(0.0..=0.8).speed(0.005).prefix("глубина ")).on_hover_text("Глубина чаши к радиусу кратера").changed();
                        changed |= ui.add(egui::DragValue::new(&mut octave.probability).range(0.0..=1.0).speed(0.005).prefix("шанс ")).on_hover_text("Вероятность кратера в ячейке").changed();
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
            if t.craters.len() < MAX_CRATER_OCTAVES && ui.small_button("+ размер кратеров").clicked() {
                let cell = t.craters.last().map_or(0.3, |o| o.cell * 0.4);
                t.craters.push(CraterOctave { cell, depth_ratio: 0.3, probability: 0.5 });
                changed = true;
            }
        });

        egui::CollapsingHeader::new(format!("{} и слои", materials.display_name_for_key(&d.regolith.material))).default_open(false).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Поверхностный материал");
                changed |= material_combo(ui, "regolith", &materials, &mut d.regolith.material, true);
            });
            changed |= slider(ui, "толщина, м", &mut d.regolith.thickness_m, 0.0..=10.0, "Средняя толщина рыхлого слоя");
            changed |= slider(ui, "разброс, м", &mut d.regolith.thickness_variation_m, 0.0..=5.0, "Амплитуда колебаний толщины");
            ui.label(RichText::new("Слои пород: где начинается каждый, доля радиуса").strong());
            let mut remove = None;
            // The generator needs at least one rock layer.
            let removable = d.layers.len() > 1;
            for (i, layer) in d.layers.iter_mut().enumerate() {
                ui.push_id(i, |ui| {
                    ui.horizontal(|ui| {
                        changed |= material_combo(ui, "layer", &materials, &mut layer.material, false);
                        changed |= ui.add(egui::Slider::new(&mut layer.top, 0.0..=2.0).text("верх")).changed();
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
            if d.layers.len() < MAX_LAYERS && ui.small_button("+ слой").clicked() {
                let top = d.layers.iter().map(|l| l.top).fold(1.0f32, f32::min) * 0.8;
                let material = d.layers.last().map_or_else(|| "basalt".to_string(), |l| l.material.clone());
                d.layers.push(LayerConfig { material, top });
                changed = true;
            }
            ui.label(RichText::new("Ядро").strong());
            ui.horizontal(|ui| {
                ui.label("материал");
                changed |= material_combo(ui, "core", &materials, &mut d.core.material, false);
            });
            changed |= slider(ui, "радиус", &mut d.core.radius, 0.0..=0.6, "Радиус ядра, доля радиуса Луны");
            changed |= slider(ui, "ячейка пустот, м", &mut d.core.hole_cell_m, 0.5..=20.0, "Шаг сетки пустот в ядре");
            changed |= slider(ui, "шанс пустоты", &mut d.core.hole_probability, 0.0..=1.0, "Вероятность пузыря в ячейке");
        });

        egui::CollapsingHeader::new("Пещеры").default_open(true).show(ui, |ui| {
            let c = &mut d.caves;
            changed |= ui.checkbox(&mut c.enabled, "пещеры").changed();
            ui.add_enabled_ui(c.enabled, |ui| {
                changed |= slider(ui, "плотность", &mut c.density, 0.0..=6.0, "Множитель числа залов, куполов, разломов и гротов");
                changed |= slider(ui, "размер", &mut c.size, 0.25..=3.0, "Множитель размеров полостей и ходов. Размеры — доли радиуса: на Луне в 10 000 вокселей залы шириной 70–150 м");
                changed |= slider(ui, "доля входов", &mut c.entrance_chance, 0.0..=1.0, "Доля верхних залов с выходом на поверхность (не меньше трёх)");
            });
        });

        egui::CollapsingHeader::new("Ледяные бассейны").default_open(false).show(ui, |ui| {
            let surface = materials.display_name_for_key(&d.regolith.material);
            let ice_name = materials.display_name_for_key("ice");
            let ice = &mut d.ice;
            changed |= ui.checkbox(&mut ice.enabled, format!("{ice_name} под слоем {surface}")).changed();
            ui.add_enabled_ui(ice.enabled, |ui| {
                let mut count = ice.basin_count as f32;
                if slider(ui, "число бассейнов", &mut count, 0.0..=24.0, "Сколько бассейнов пытаемся разместить; у точки высадки часть отбрасывается") {
                    ice.basin_count = count as u32;
                    changed = true;
                }
                changed |= slider(ui, "радиус от, рад", &mut ice.radius_min, 0.02..=0.6, "Наименьший угловой радиус бассейна");
                changed |= slider(ui, "радиус до, рад", &mut ice.radius_max, 0.02..=0.8, "Наибольший угловой радиус бассейна");
                changed |= slider(ui, "толщина от, м", &mut ice.thickness_min_m, 0.2..=10.0, &format!("Толщина слоя {ice_name} внутри бассейна"));
                changed |= slider(ui, "толщина до, м", &mut ice.thickness_max_m, 0.2..=15.0, &format!("Толщина слоя {ice_name} внутри бассейна"));
                changed |= slider(ui, "кровля, м", &mut ice.roof_gap_max_m, 0.0..=10.0, &format!("Наибольший слой породы между {surface} и {ice_name}"));
                changed |= slider(ui, "к полюсам", &mut ice.polar_bias, 0.0..=1.0, "0 — где угодно, 1 — у полюсов");
                changed |= slider(ui, "пологость берега", &mut ice.shore_taper, 0.05..=1.0, &format!("Доля радиуса, на которой слой {ice_name} истончается к берегу"));
                ice.radius_max = ice.radius_max.max(ice.radius_min);
                ice.thickness_max_m = ice.thickness_max_m.max(ice.thickness_min_m);
            });
        });

        egui::CollapsingHeader::new("Высадка и физика").default_open(false).show(ui, |ui| {
            let dir = Vec3::from_array(d.spawn_direction).normalize_or(Vec3::Y);
            let mut lat = dir.y.clamp(-1.0, 1.0).asin().to_degrees();
            let mut lon = dir.x.atan2(dir.z).to_degrees();
            let a = ui.add(egui::Slider::new(&mut lat, -90.0..=90.0).text("широта высадки, °")).on_hover_text("У полюса сетки вокселей земля лежит ровно; около ±45° каждый воксель — ступенька");
            let b = ui.add(egui::Slider::new(&mut lon, -180.0..=180.0).text("долгота высадки, °"));
            if a.changed() || b.changed() {
                let (lat, lon) = (lat.to_radians(), lon.to_radians());
                d.spawn_direction = [lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos()];
                changed = true;
            }
            let p = &mut d.physics;
            changed |= slider(ui, "тяжесть, м/с²", &mut p.surface_gravity, 0.1..=10.0, "Тяжесть целой Луны на средней поверхности");
            let mut days = p.orbit_period_s / 86_400.0;
            if log_slider(ui, "орбита, сутки", &mut days, 0.1..=100.0, "Период обращения; целая Луна делает один оборот за орбиту") {
                p.orbit_period_s = days * 86_400.0;
                changed = true;
            }
            changed |= log_slider(ui, "ускорение неба ×", &mut p.time_scale, 1.0..=100_000.0, "Ускоряет вращение и орбиту, чтобы видеть движение неба");
            changed |= slider(ui, "полный поток", &mut p.flow_gravity_fraction, 0.0..=1.0, "Доля тяжести, выше которой обломки текут с полной скоростью");
            changed |= slider(ui, "парение", &mut p.float_gravity_fraction, 0.0..=0.5, "Ниже этой доли обломки зависают");
            if p.float_gravity_fraction > p.flow_gravity_fraction {
                p.float_gravity_fraction = p.flow_gravity_fraction;
            }
        });
        changed
    }

    fn actions_ui(&mut self, ui: &mut egui::Ui) {
        let generating = self.generation.is_some();
        ui.horizontal(|ui| {
            let label = if self.draft == self.current { "Создать заново" } else { "Сгенерировать" };
            if ui
                .add_enabled(!generating, egui::Button::new(RichText::new(label).strong()))
                .on_hover_text("Заменяет текущую Луну, её постройки и прогресс")
                .clicked()
            {
                self.start_generation(false);
            }
            if ui.add_enabled(self.draft != self.current, egui::Button::new("Отменить правки")).on_hover_text("Вернуть настройки текущей Луны").clicked() {
                self.draft = self.current.clone();
                self.changed_at = Some(Instant::now());
            }
            if ui.button("По умолчанию").on_hover_text("Встроенные настройки с новым случайным seed").clicked() {
                self.draft = config_for_seed(random_seed());
                self.changed_at = Some(Instant::now());
            }
        });
        if let Some((_, started, _)) = &self.generation {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(format!("Генерация… {:.0} с (можно играть дальше)", started.elapsed().as_secs_f32()));
            });
            ui.ctx().request_repaint();
        } else if self.draft != self.current {
            ui.label(RichText::new("Изменённые настройки применятся после генерации").weak());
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
    fn default_moon_starts_on_the_pad_inside_the_spawn_crater() {
        let materials = vi_world::test_util::load_materials();
        let config = WorldConfig::default();
        let mut game = Game::new(config.clone(), materials).unwrap();
        let up = game.spawn.frame.up;
        let floor = crate::scene::top_solid_radius(&game.world, up);
        game.install_launch_site();
        let (origin, _) = game.machines.rocket_placement().expect("the launch pad must fit in the crater");
        let radial = origin - game.world.center();
        assert!(radial.normalize().abs_diff_eq(up, 0.00001));
        // Foundation bottom over the crater floor centre: within a metre, never buried.
        let gap_m = (radial.dot(up) - floor) * vi_core::units::WORLD_VOXEL_SIZE_M - vi_machines::PLATFORM_HEIGHT_M;
        assert!((0.0..=1.0).contains(&gap_m), "pad gap {gap_m} m");
        assert_eq!(game.machines.count(), 2);
        assert_eq!(game.player.feet, game.rocket_stand().unwrap().0);
    }
    #[test]
    fn generated_moon_replaces_old_save_and_is_selected_on_restart() {
        let dir = std::env::temp_dir().join(format!("vi-generated-moon-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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
        let mut panel = WorldGenPanel::new(materials.clone(), old_config, Some(dir.join("saves")));
        panel.persist_generated(&mut generated, &mut saver).unwrap();

        let entries = crate::save::list_saves(&dir.join("saves")).unwrap();
        let selected = entries
            .iter()
            .find(|e| e.config.as_ref() == Some(&config))
            .unwrap();
        let restored = crate::save::load_game(selected, materials).unwrap();
        assert_eq!(restored.time, 42.0, "the old save with the same seed must not return");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn preview_shades_a_disc_and_reports_relief() {
        let mut config = WorldConfig::default();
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
        let mut config = WorldConfig::default();
        config.radius_voxels = 1024;
        let mut panel = WorldGenPanel::new(materials, config, None);
        panel.open = true;
        let ctx = egui::Context::default();
        // Generous: the geology cut builds on a background thread and starves when the whole suite runs in parallel.
        let deadline = Instant::now() + Duration::from_secs(120);
        while (panel.texture.is_none() || panel.section.is_none()) && Instant::now() < deadline {
            ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui.ctx())).drop_without_applying_deltas();
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(panel.texture.is_some(), "preview never arrived");
        assert_eq!(panel.shown_key, preview_key(&panel.draft));
        assert!(panel.section.is_some(), "geology cut never arrived");
        assert_eq!(panel.section_key, section_key(&panel.draft));
    }
}
