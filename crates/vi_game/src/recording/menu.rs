//! The F6 window: start and stop a recording, list and delete recordings.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use egui::{Align2, Color32, RichText};

use super::format::Mode;
use super::store::{self, Entry};

/// What the player clicked.
pub enum Action {
    Start(Mode),
    Stop,
    Delete(String),
}

/// A recording in progress, as the window shows it.
pub struct Live {
    pub name: String,
    pub mode: Mode,
    pub elapsed_s: f64,
    pub ticks: u64,
    pub bytes: u64,
}

pub struct RecordingMenu {
    pub open: bool,
    dir: Option<PathBuf>,
    entries: Vec<Entry>,
    refreshed: Option<Instant>,
    /// Message and whether it is an error.
    pub status: Option<(String, bool)>,
    confirm_delete: Option<String>,
}

impl Default for RecordingMenu {
    fn default() -> Self {
        Self { open: false, dir: store::recordings_dir().ok(), entries: Vec::new(), refreshed: None, status: None, confirm_delete: None }
    }
}

impl RecordingMenu {
    pub fn refresh(&mut self) {
        if let Some(dir) = &self.dir {
            self.entries = store::list(dir);
        }
        self.refreshed = Some(Instant::now());
    }

    pub fn say(&mut self, text: impl Into<String>, error: bool) {
        self.status = Some((text.into(), error));
        self.refresh();
    }

    /// Deletes a listed recording; `Ok` text for the status line.
    pub fn delete(&mut self, name: &str) {
        let result = self.dir.as_deref().map(|dir| store::delete(dir, name));
        match result {
            Some(Ok(())) => self.say(format!("Удалено: {name}"), false),
            Some(Err(error)) => self.say(format!("Не удалось удалить: {error:#}"), true),
            None => self.say("Папка записей недоступна", true),
        }
    }

    /// Draws the window (when open) and the red indicator (always while recording).
    pub fn draw(&mut self, ctx: &egui::Context, live: Option<&Live>) -> Option<Action> {
        if let Some(live) = live {
            egui::Area::new("recording_indicator".into())
                .anchor(Align2::CENTER_TOP, [0.0, 8.0])
                .interactable(false)
                .show(ctx, |ui| {
                    ui.label(RichText::new(format!("● REC {} · {} · {}", store::duration_text(live.elapsed_s), live.mode.label(), store::size_text(live.bytes)))
                        .color(Color32::from_rgb(255, 80, 70)).strong().size(15.0));
                });
        }
        if !self.open { return None; }
        if self.refreshed.is_none_or(|t| t.elapsed() > Duration::from_secs(3)) { self.refresh(); }
        let mut action = None;
        egui::Window::new("Записи [F6]")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.set_min_width(620.0);
                if let Some(dir) = &self.dir {
                    ui.label(RichText::new(dir.display().to_string()).monospace().size(12.0).weak());
                }
                if let Some((text, error)) = &self.status {
                    let color = if *error { Color32::from_rgb(255, 120, 110) } else { Color32::from_rgb(140, 220, 160) };
                    ui.label(RichText::new(text).color(color));
                }
                ui.add_space(6.0);
                ui.horizontal(|ui| match live {
                    Some(live) => {
                        ui.label(RichText::new(format!("● Идёт запись ({}) {} · {} тиков · {}",
                            live.mode.label(), store::duration_text(live.elapsed_s), live.ticks, store::size_text(live.bytes)))
                            .color(Color32::from_rgb(255, 80, 70)));
                        if ui.button("Стоп").clicked() { action = Some(Action::Stop); }
                    }
                    None => {
                        if ui.button("Запись: рендеринг").clicked() { action = Some(Action::Start(Mode::Render)); }
                        if ui.button("Запись: мир/постройки").clicked() { action = Some(Action::Start(Mode::World)); }
                        ui.add_enabled(false, egui::Button::new("Стоп"));
                    }
                });
                ui.separator();
                if self.entries.is_empty() {
                    ui.label("Записей пока нет.");
                    return;
                }
                egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                    egui::Grid::new("recordings_list").num_columns(5).spacing([16.0, 6.0]).striped(true).show(ui, |ui| {
                        for head in ["Запись (UTC)", "Длительность", "Тип", "Размер", ""] {
                            ui.label(RichText::new(head).weak());
                        }
                        ui.end_row();
                        for entry in &self.entries {
                            let s = &entry.summary;
                            let busy = live.is_some_and(|l| l.name == s.name);
                            ui.label(RichText::new(&s.name).monospace()).on_hover_text(entry.path.display().to_string());
                            ui.label(store::duration_text(s.duration_s));
                            ui.label(s.mode.label());
                            ui.label(store::size_text(entry.bytes));
                            let confirming = self.confirm_delete.as_deref() == Some(s.name.as_str());
                            let label = if confirming { "Точно удалить?" } else { "Удалить" };
                            if ui.add_enabled(!busy, egui::Button::new(label)).clicked() {
                                if confirming {
                                    self.confirm_delete = None;
                                    action = Some(Action::Delete(s.name.clone()));
                                } else {
                                    self.confirm_delete = Some(s.name.clone());
                                }
                            }
                            ui.end_row();
                        }
                    });
                });
            });
        action
    }
}
