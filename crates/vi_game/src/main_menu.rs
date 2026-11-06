//! Main menu and explicit save selection. Creating a preview never writes a save.
use crate::save::{self, SaveEntry};
use std::path::PathBuf;
use vi_core::config::WorldConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Screen {
    Main,
    Saves,
    New,
}
pub enum Action {
    Resume,
    Settings,
    Exit,
    Load(SaveEntry),
    Delete { root: PathBuf, entry: SaveEntry },
    Create { name: String, config: WorldConfig },
}
pub(crate) struct ShaderWarmup {
    updates: std::sync::mpsc::Receiver<u8>,
    percent: u8,
    finished: Option<std::time::Instant>,
}

impl ShaderWarmup {
    pub fn new(updates: std::sync::mpsc::Receiver<u8>) -> Self {
        Self { updates, percent: 0, finished: None }
    }

    pub fn progress(&mut self) -> Option<u8> {
        loop {
            match self.updates.try_recv() {
                Ok(percent) => self.percent = percent,
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    if self.percent != 100 { return None; }
                    self.finished.get_or_insert_with(std::time::Instant::now);
                    break;
                }
            }
        }
        (!self.finished.is_some_and(|time| time.elapsed() >= std::time::Duration::from_secs(1)))
            .then_some(self.percent)
    }

    pub fn draw(ctx: &egui::Context, percent: u8) {
        egui::Area::new(egui::Id::new("shader_warmup"))
            .anchor(egui::Align2::RIGHT_BOTTOM, [-16.0, -16.0])
            .order(egui::Order::Foreground)
            .interactable(false)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.label("Подготовка шейдеров");
                    ui.add(egui::ProgressBar::new(f32::from(percent) / 100.0)
                        .desired_width(180.0).text(format!("{percent}%")));
                });
            });
    }
}

pub struct MainMenu {
    pub active: bool,
    pub in_game: bool,
    pub loading: Option<String>,
    pub error: Option<String>,
    screen: Screen,
    root: PathBuf,
    entries: Vec<SaveEntry>,
    selected: Option<usize>,
    delete_target: Option<PathBuf>,
    name: String,
    seed: String,
    config: WorldConfig,
}
impl MainMenu {
    pub fn new(root: PathBuf, config: WorldConfig) -> Self {
        Self {
            active: true,
            in_game: false,
            loading: None,
            error: None,
            screen: Screen::Main,
            root,
            entries: Vec::new(),
            selected: None,
            delete_target: None,
            name: "Новая Луна".into(),
            seed: config.seed.to_string(),
            config,
        }
    }
    pub fn enter_game(&mut self) {
        self.active = false;
        self.in_game = true;
        self.loading = None;
        self.error = None;
    }
    pub fn open(&mut self) {
        self.active = true;
        self.screen = Screen::Main;
        self.error = None;
    }
    pub fn back(&mut self) -> Option<Action> {
        if self.loading.is_some() {
            return None;
        }
        if self.screen != Screen::Main {
            self.screen = Screen::Main;
            None
        } else {
            self.in_game.then_some(Action::Resume)
        }
    }
    fn refresh(&mut self) {
        match save::list_saves(&self.root) {
            Ok(entries) => {
                self.entries = entries;
                self.selected = None;
                self.error = None;
            }
            Err(e) => self.error = Some(format!("Не удалось прочитать сохранения: {e:#}")),
        }
    }
    pub fn delete_finished(&mut self, result: anyhow::Result<()>) {
        self.loading = None;
        match result {
            Ok(()) => self.refresh(),
            Err(error) => self.error = Some(format!("Не удалось удалить сохранение: {error:#}")),
        }
    }
    pub fn draw(&mut self, root: &mut egui::Ui) -> Option<Action> {
        if !self.active {
            return None;
        }
        let mut action = None;
        let ctx = root.ctx().clone();
        let viewport = ctx.content_rect();
        let width = match self.screen {
            Screen::Main => 360.0_f32,
            Screen::Saves => 800.0,
            Screen::New => 520.0,
        }
        .min((viewport.width() - 48.0).max(160.0));
        let mut delete_confirmed = false;
        let mut delete_cancelled = false;
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(egui::Color32::from_rgb(10, 15, 24)))
            .show(root, |_| {});
        egui::Window::new("Главное меню")
            .id(egui::Id::new("main_menu_content"))
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .title_bar(false)
            .collapsible(false)
            .resizable(false)
            .movable(false)
            .default_width(width)
            .min_width(width)
            .max_width(width)
            .max_height((viewport.height() - 48.0).max(120.0))
            .vscroll(self.screen != Screen::Saves)
            .frame(egui::Frame::NONE)
            .show(&ctx, |ui| {
                ui.visuals_mut().override_text_color = Some(egui::Color32::from_rgb(224, 230, 238));
                ui.set_width(width);
                ui.with_layout(egui::Layout::top_down(egui::Align::Center), |ui| {
                    ui.heading(
                        egui::RichText::new("VOXEL INDUSTRY")
                            .size(34.0)
                            .color(egui::Color32::from_rgb(238, 184, 84)),
                    );
                    ui.label("Промышленность на Луне");
                    ui.add_space(30.0);
                    if let Some(loading) = &self.loading {
                        ui.allocate_ui_with_layout(
                            egui::vec2(ui.available_width(), 76.0),
                            egui::Layout::top_down(egui::Align::Center),
                            |ui| {
                                ui.spinner();
                                ui.label(egui::RichText::new(loading).size(21.0));
                                ui.label("Подготовка выполняется в фоне.");
                            },
                        );
                    } else {
                        match self.screen {
                            Screen::Main => {
                                let button = |ui: &mut egui::Ui, text: &str| {
                                    ui.add_sized(
                                        [ui.available_width().min(300.0), 44.0],
                                        egui::Button::new(text),
                                    )
                                    .clicked()
                                };
                                if self.in_game && button(ui, "Продолжить") {
                                    action = Some(Action::Resume);
                                }
                                if button(ui, "Новая игра") {
                                    self.screen = Screen::New;
                                    self.seed = crate::worldgen::random_seed().to_string();
                                }
                                if button(ui, "Загрузить игру") {
                                    self.refresh();
                                    self.screen = Screen::Saves;
                                }
                                if button(ui, "Настройки") {
                                    action = Some(Action::Settings);
                                }
                                if button(ui, "Выйти из игры") {
                                    action = Some(Action::Exit);
                                }
                            }
                            Screen::Saves => {
                                ui.heading("Сохранения");
                                ui.add_space(12.0);
                                if self.entries.is_empty() {
                                    ui.label("Сохранений пока нет. Создайте новую Луну.");
                                }
                                egui::ScrollArea::vertical()
                                    .max_height((viewport.height() - 400.0).clamp(40.0, 640.0))
                                    .show(ui, |ui| {
                                        for (i, entry) in self.entries.iter().enumerate() {
                                            let detail = entry
                                                .config
                                                .as_ref()
                                                .map(|c| {
                                                    format!(
                                                        "Seed {} · радиус {:.1} м",
                                                        c.seed,
                                                        c.radius_voxels as f32
                                                            * vi_core::units::WORLD_VOXEL_SIZE_M
                                                    )
                                                })
                                                .unwrap_or_default();
                                            let time = entry
                                                .header
                                                .as_ref()
                                                .map(|h| {
                                                    format!(
                                                        " · {:.0} мин · {}",
                                                        h.time_s / 60.0,
                                                        &h.save_id.as_str()[..8]
                                                    )
                                                })
                                                .unwrap_or_default();
                                            let label = format!(
                                                "{}\n{detail}{time}{}",
                                                entry.name,
                                                if entry.legacy {
                                                    " · прежний формат"
                                                } else {
                                                    ""
                                                }
                                            );
                                            if ui
                                                .add_sized(
                                                    [ui.available_width().min(760.0), 62.0],
                                                    egui::Button::new(label)
                                                        .selected(self.selected == Some(i)),
                                                )
                                                .clicked()
                                            {
                                                self.selected = Some(i);
                                            }
                                            if let Some(error) = &entry.error {
                                                ui.colored_label(egui::Color32::LIGHT_RED, error);
                                            }
                                            ui.add_space(6.0);
                                        }
                                    });
                                ui.add_space(10.0);
                                let selected = self.selected.and_then(|i| self.entries.get(i));
                                if ui
                                    .add_enabled(
                                        selected.is_some_and(|e| e.error.is_none()),
                                        egui::Button::new("Загрузить выбранное")
                                            .min_size(egui::vec2(300.0, 40.0)),
                                    )
                                    .clicked()
                                {
                                    action = selected.cloned().map(Action::Load);
                                }
                                if ui
                                    .add_enabled(
                                        selected.is_some(),
                                        egui::Button::new("Удалить выбранное")
                                            .min_size(egui::vec2(300.0, 32.0))
                                            .fill(egui::Color32::from_rgb(116, 43, 43)),
                                    )
                                    .clicked()
                                {
                                    self.delete_target = selected.map(|entry| entry.path.clone());
                                }
                                if ui
                                    .add_sized(
                                        [300.0, 32.0],
                                        egui::Button::new("Обновить список"),
                                    )
                                    .clicked()
                                {
                                    self.refresh();
                                }
                                if ui
                                    .add_sized([300.0, 32.0], egui::Button::new("Назад"))
                                    .clicked()
                                {
                                    self.screen = Screen::Main;
                                }
                            }
                            Screen::New => {
                                ui.heading("Новое прохождение");
                                ui.add_space(12.0);
                                let form_width = width.min(400.0);
                                ui.label("Название");
                                ui.add_sized(
                                    [form_width, 24.0],
                                    egui::TextEdit::singleline(&mut self.name)
                                        .char_limit(80)
                                        .horizontal_align(egui::Align::Center),
                                );
                                ui.label("Seed");
                                ui.allocate_ui_with_layout(
                                    egui::vec2(form_width, 28.0),
                                    egui::Layout::left_to_right(egui::Align::Center)
                                        .with_main_align(egui::Align::Center),
                                    |ui| {
                                        ui.add_sized(
                                            [form_width - 108.0, 24.0],
                                            egui::TextEdit::singleline(&mut self.seed)
                                                .char_limit(10)
                                                .horizontal_align(egui::Align::Center),
                                        );
                                        if ui
                                            .add_sized(
                                                [100.0, 24.0],
                                                egui::Button::new("Случайный"),
                                            )
                                            .clicked()
                                        {
                                            self.seed = crate::worldgen::random_seed().to_string();
                                        }
                                    },
                                );
                                ui.add_space(10.0);
                                let mut radius_voxels =
                                    self.config.radius_voxels.clamp(1024, 10_000);
                                ui.label("Радиус Луны, воксели");
                                let radius_changed = ui.allocate_ui_with_layout(
                                    egui::vec2(form_width, 28.0),
                                    egui::Layout::left_to_right(egui::Align::Center)
                                        .with_main_align(egui::Align::Center),
                                    |ui| {
                                        let changed = ui
                                            .add_sized(
                                                [form_width - 72.0, 24.0],
                                                egui::Slider::new(
                                                    &mut radius_voxels,
                                                    1024..=10_000,
                                                ),
                                            )
                                            .changed();
                                        ui.add_sized(
                                            [64.0, 24.0],
                                            egui::Label::new(radius_voxels.to_string()),
                                        );
                                        changed
                                    },
                                )
                                .inner;
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{:.1} м",
                                        radius_voxels as f32
                                            * vi_core::units::WORLD_VOXEL_SIZE_M,
                                    ))
                                    .weak(),
                                );
                                if radius_changed || self.config.radius_voxels != radius_voxels {
                                    self.config.radius_voxels = radius_voxels;
                                    self.config.heightmap_resolution =
                                        Some((self.config.radius_voxels / 3).clamp(64, 1365));
                                }
                                if radius_voxels > 5000 {
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new("Радиус больше 5000 вокселей увеличивает объём мира: генерация и подгрузка регионов потребуют больше процессорного времени и оперативной памяти. Видеопамять зависит от дальности прорисовки.")
                                                .color(egui::Color32::from_rgb(245, 190, 92)),
                                        )
                                        .wrap(),
                                    );
                                }
                                ui.collapsing("Параметры поверхности", |ui| {
                                    ui.add(
                                        egui::Slider::new(
                                            &mut self.config.terrain.hills_amplitude,
                                            0.0..=0.05,
                                        )
                                        .text("Высота холмов"),
                                    );
                                    ui.add(
                                        egui::Slider::new(
                                            &mut self.config.terrain.mountain_height,
                                            0.0..=0.15,
                                        )
                                        .text("Высота гор"),
                                    );
                                    ui.add(
                                        egui::Slider::new(
                                            &mut self.config.regolith.thickness_m,
                                            0.0..=20.0,
                                        )
                                        .text("Реголит, м"),
                                    );
                                });
                                ui.add_space(16.0);
                                let seed = self.seed.parse::<u32>().ok();
                                let valid = seed.is_some() && !self.name.trim().is_empty();
                                if ui
                                    .add_enabled(
                                        valid,
                                        egui::Button::new("Создать и начать")
                                            .min_size(egui::vec2(form_width, 44.0)),
                                    )
                                    .clicked()
                                {
                                    let mut config = self.config.clone();
                                    config.seed = seed.unwrap();
                                    action = Some(Action::Create {
                                        name: self.name.trim().to_string(),
                                        config,
                                    });
                                }
                                if seed.is_none() {
                                    ui.colored_label(
                                        egui::Color32::LIGHT_RED,
                                        "Seed должен быть целым числом от 0 до 4294967295",
                                    );
                                }
                                if ui
                                    .add_sized(
                                        [form_width, 32.0],
                                        egui::Button::new("Назад"),
                                    )
                                    .clicked()
                                {
                                    self.screen = Screen::Main;
                                }
                            }
                        }
                    }
                    if let Some(error) = &self.error {
                        ui.add_space(16.0);
                        ui.colored_label(egui::Color32::LIGHT_RED, error);
                    }
                });
            });
        if let Some(target) = &self.delete_target {
            let name = self
                .entries
                .iter()
                .find(|entry| &entry.path == target)
                .map(|entry| entry.name.as_str()).unwrap_or("выбранное сохранение");
            egui::Modal::new(egui::Id::new("delete save confirmation")).show(&ctx, |ui| {
                ui.set_width(360.0_f32.min((viewport.width() - 40.0).max(100.0)));
                ui.heading("Удалить сохранение?");
                ui.label(format!(
                    "Сохранение «{name}» будет удалено без возможности восстановления."
                ));
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new("Удалить")
                                .fill(egui::Color32::from_rgb(150, 48, 48)),
                        )
                        .clicked()
                    {
                        delete_confirmed = true;
                    }
                    if ui.button("Отмена").clicked() {
                        delete_cancelled = true;
                    }
                });
            });
        }
        if delete_cancelled {
            self.delete_target = None;
        } else if delete_confirmed {
            if let Some(target) = self.delete_target.take() {
                if let Some(entry) = self.entries.iter().find(|entry| entry.path == target) {
                    action = Some(Action::Delete {
                        root: self.root.clone(),
                        entry: entry.clone(),
                    });
                }
            }
        }
        action
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shader_warmup_draws_reported_percentage_at_bottom_right() {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut warmup = ShaderWarmup::new(rx);
        assert_eq!(warmup.progress(), Some(0));
        tx.send(33).unwrap();
        tx.send(83).unwrap();
        let percent = warmup.progress().unwrap();
        assert_eq!(percent, 83);

        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
        let render = || ctx.run_ui(
            egui::RawInput { screen_rect: Some(screen), ..Default::default() },
            |_| ShaderWarmup::draw(&ctx, percent),
        );
        render().textures_delta.clear(); // Let egui measure the anchored area.
        let mut output = render();
        output.textures_delta.clear();
        assert!(output.shapes.iter().any(|shape| {
            matches!(&shape.shape, egui::Shape::Text(text)
                if text.galley.text() == "83%" && text.pos.x > 600.0 && text.pos.y > 500.0)
        }));

        tx.send(100).unwrap();
        drop(tx);
        assert_eq!(warmup.progress(), Some(100));
    }

    #[test]
    fn startup_and_back_do_not_enter_or_create_a_world() {
        let mut menu = MainMenu::new(
            std::env::temp_dir().join("vi-menu-no-save"),
            WorldConfig::default(),
        );
        assert!(menu.active && !menu.in_game);
        assert!(menu.back().is_none());
        menu.screen = Screen::New;
        assert!(menu.back().is_none());
        assert_eq!(menu.screen, Screen::Main);
        menu.enter_game();
        menu.open();
        assert!(matches!(menu.back(), Some(Action::Resume)));
    }
    #[test]
    fn every_screen_draws_without_a_game_or_save_files() {
        let mut menu = MainMenu::new(
            std::env::temp_dir().join("vi-menu-ui"),
            WorldConfig::default(),
        );
        let ctx = egui::Context::default();
        for screen in [Screen::Main, Screen::Saves, Screen::New] {
            menu.screen = screen;
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(800.0, 600.0),
                    )),
                    ..Default::default()
                },
                |ui| {
                    menu.draw(ui);
                },
            );
            output.textures_delta.clear();
            assert!(!output.shapes.is_empty());
        }
    }
}
