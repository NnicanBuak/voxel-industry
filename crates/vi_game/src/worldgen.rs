//! World generator panel: choose a seed, preview the surface, and build a new moon with defaults.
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
use vi_core::config::{LayerConfig, WorldConfig};
use vi_core::units::WORLD_VOXEL_SIZE_M;
use vi_core::MaterialRegistry;

use crate::game::Game;

/// Preview edge, pixels.
const PREVIEW_SIZE: usize = 256;
/// Quiet time after the last slider change before the preview is rebuilt.
const PREVIEW_DEBOUNCE: Duration = Duration::from_millis(150);
/// Relief exaggeration in the preview; real hills are a fraction of a percent of the radius.
const PREVIEW_RELIEF: f32 = 4.0;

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
    /// Ice basin profile along a great circle through the poles, cached per (seed, radius):
    /// one `(angle, top, bottom)` entry per ice-bearing sample, depths in voxels.
    ice_section: std::cell::RefCell<Option<((u32, u32), Vec<(f32, f32, f32)>)>>,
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

/// Seed from the clock, for new default worlds and the dice button.
pub fn random_seed() -> u32 {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    vi_core::noise::hash3(glam::IVec3::new(nanos as i32, (nanos >> 32) as i32, 0x5eed), 0x9e37_79b9)
}

/// Standard new-world settings with the only user-selected generation input.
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
        self.draft = config_for_seed(config.seed);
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
            draft: config_for_seed(current.seed),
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
            ice_section: std::cell::RefCell::new(None),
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
        let config = if resume {
            self.draft.clone()
        } else {
            config_for_seed(self.draft.seed)
        };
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
        egui::Window::new("Генератор мира")
            .open(&mut open)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .default_width(420.0)
            .resizable(true)
            .show(ctx, |ui| {
                self.preview_ui(ui);
                ui.separator();
                changed |= self.settings_ui(ui);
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
        self.paint_ice_basins(&painter, centre, radius, color("ice"));
        painter.text(rect.left_top(), egui::Align2::LEFT_TOP, "геологический разрез", egui::FontId::proportional(11.0), Color32::from_white_alpha(160));
    }

    /// Subsurface ice basins are thin, wide lenses under the sand; drawn as arcs along the cut.
    fn paint_ice_basins(&self, painter: &egui::Painter, centre: egui::Pos2, radius: f32, fill: Color32) {
        let d = &self.draft;
        if !d.ice.enabled {
            return;
        }
        let key = (d.seed, d.radius_voxels);
        let mut cache = self.ice_section.borrow_mut();
        if cache.as_ref().is_none_or(|(k, _)| *k != key) {
            let spawn = vi_world::generator::select_spawn_direction(d);
            let mut samples = Vec::new();
            if let Some(ice) = vi_world::ice_oceans::IceOceanGenerator::new(d, spawn, 128) {
                let cover = d.voxels(d.regolith.thickness_m);
                for i in 0..360 {
                    let angle = i as f32 * std::f32::consts::TAU / 360.0;
                    let dir = Vec3::new(angle.sin(), angle.cos(), 0.0);
                    if let Some((top, bottom)) = ice.span_at(dir, cover) {
                        samples.push((angle, top, bottom));
                    }
                }
            }
            *cache = Some((key, samples));
        }
        let Some((_, samples)) = cache.as_ref() else { return };
        let scale = radius / d.radius_voxels as f32;
        let point = |angle: f32, depth: f32| {
            let r = (d.radius_voxels as f32 - depth) * scale;
            centre + egui::vec2(angle.sin(), -angle.cos()) * r
        };
        let step = std::f32::consts::TAU / 360.0;
        for &(angle, top, bottom) in samples {
            // Never thinner than two pixels, so shallow lenses stay visible.
            let bottom = bottom.max(top + 2.0 / scale);
            let quad = vec![point(angle, top), point(angle + step, top), point(angle + step, bottom), point(angle, bottom)];
            painter.add(egui::Shape::convex_polygon(quad, fill, egui::Stroke::NONE));
        }
    }

    fn settings_ui(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label("Seed");
            changed |= ui.add(egui::DragValue::new(&mut self.draft.seed)).changed();
            if ui.button("🎲 Случайный").clicked() {
                self.draft.seed = random_seed();
                changed = true;
            }
        });
        let radius_m = self.draft.radius_voxels as f32 * WORLD_VOXEL_SIZE_M;
        ui.label(RichText::new(format!(
            "Радиус {} вокселей ({radius_m:.1} м); остальные параметры фиксированы.",
            self.draft.radius_voxels,
        )).weak());
        changed
    }
    fn actions_ui(&mut self, ui: &mut egui::Ui) {
        let generating = self.generation.is_some();
        ui.horizontal(|ui| {
            let label = if self.draft.seed == self.current.seed { "Создать заново" } else { "Сгенерировать" };
            if ui
                .add_enabled(!generating, egui::Button::new(RichText::new(label).strong()))
                .on_hover_text("Заменяет текущий мир новым")
                .clicked()
            {
                self.start_generation(false);
            }
        });
        if let Some((_, started, _)) = &self.generation {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(format!("Генерация… {:.0} с", started.elapsed().as_secs_f32()));
            });
            ui.ctx().request_repaint();
        } else if self.draft.seed != self.current.seed {
            ui.label(RichText::new("Новый seed применится после генерации").weak());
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
        let clearance_m = (radial.dot(up) - floor) * vi_core::units::WORLD_VOXEL_SIZE_M;
        assert!((clearance_m - game.player.config.jump_height * 0.5).abs() < 0.002);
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
        let deadline = Instant::now() + Duration::from_secs(20);
        while panel.texture.is_none() && Instant::now() < deadline {
            ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui.ctx())).drop_without_applying_deltas();
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(panel.texture.is_some(), "preview never arrived");
        assert_eq!(panel.shown_key, preview_key(&panel.draft));
    }
}
