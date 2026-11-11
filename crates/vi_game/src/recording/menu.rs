//! The F6 window: start and stop a recording, list and delete recordings.

use std::path::{Path, PathBuf};
use std::process::Child;
use std::time::{Duration, Instant};

use egui::{Align2, Color32, RichText};

use super::format::Mode;
use super::store::{self, Entry};

/// What the player clicked.
pub enum Action {
    Start(Mode),
    Stop,
    Delete(String),
    Replay(String),
}

/// Arguments of the child process that replays `name` visibly in a game window.
pub fn replay_args(name: &str) -> Vec<String> {
    vec!["--replay-window".to_owned(), name.to_owned()]
}

/// `<temp>/voxel-industry/replay/<name>.txt`: stdout and stderr of the replay window process.
pub fn replay_report_path(temp: &Path, name: &str) -> PathBuf {
    temp.join("voxel-industry").join("replay").join(format!("{name}.txt"))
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
    /// Recording being renamed and the text of the editable part of its new name.
    renaming: Option<(String, String)>,
    rename_mode: Mode,
    /// Running replay processes by recording name.
    replays: Vec<(String, Child)>,
}

impl Default for RecordingMenu {
    fn default() -> Self {
        Self { open: false, dir: store::recordings_dir().ok(), entries: Vec::new(), refreshed: None, status: None, confirm_delete: None, renaming: None, rename_mode: Mode::Render, replays: Vec::new() }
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

    /// Opens the delete confirmation for `name`.
    pub fn request_delete(&mut self, name: &str) {
        self.confirm_delete = Some(name.to_owned());
    }

    /// Confirms a pending deletion; returns the name to delete.
    pub fn confirm(&mut self) -> Option<String> {
        self.confirm_delete.take()
    }

    pub fn cancel_delete(&mut self) {
        self.confirm_delete = None;
    }

    pub fn pending_delete(&self) -> Option<&str> {
        self.confirm_delete.as_deref()
    }

    /// Whether a replay process of `name` is still running (reaps finished ones).
    pub fn replay_running(&mut self, name: &str) -> bool {
        self.replays.retain_mut(|(_, child)| matches!(child.try_wait(), Ok(None)));
        self.replays.iter().any(|(n, _)| n == name)
    }

    /// Starts `<current exe> --replay-window <name>`; its report goes to the report file.
    pub fn replay(&mut self, name: &str) {
        if self.replay_running(name) {
            return self.say(format!("Воспроизведение уже идёт: {name}"), true);
        }
        let report = replay_report_path(&std::env::temp_dir(), name);
        let spawned = (|| -> anyhow::Result<Child> {
            use anyhow::Context;
            if let Some(parent) = report.parent() { std::fs::create_dir_all(parent)?; }
            let out = std::fs::File::create(&report).context("файл отчёта")?;
            let err = out.try_clone()?;
            let exe = std::env::current_exe().context("путь к exe")?;
            Ok(std::process::Command::new(exe).args(replay_args(name)).stdout(out).stderr(err).spawn()?)
        })();
        match spawned {
            Ok(child) => {
                self.replays.push((name.to_owned(), child));
                self.say(format!("Воспроизведение запущено: {name}. Отчёт: {}", report.display()), false);
            }
            Err(error) => self.say(format!("Не удалось запустить воспроизведение: {error:#}"), true),
        }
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

    /// Renames `old` to `<new_base><type suffix>`. Refuses a recording that is being recorded or replayed.
    fn rename(&mut self, old: &str, new_base: &str, recording_now: bool) -> bool {
        if recording_now || self.replay_running(old) {
            self.say("Нельзя переименовать запись, которая записывается или воспроизводится", true);
            return false;
        }
        let Some(dir) = self.dir.clone() else {
            self.say("Папка записей недоступна", true);
            return false;
        };
        match store::rename(&dir, old, new_base) {
            Ok(new) => { self.say(format!("Переименовано: {old} → {new}"), false); true }
            Err(error) => { self.say(format!("Не удалось переименовать: {error:#}"), true); false }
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
        let mut request = None;
        let mut start_rename: Option<(String, String, Mode)> = None;
        let names: Vec<String> = self.entries.iter().map(|e| e.summary.name.clone()).collect();
        let running: Vec<String> = names.into_iter().filter(|n| self.replay_running(n)).collect();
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
                            ui.horizontal(|ui| {
                                let playing = running.contains(&s.name);
                                let label = if playing { "▶ Идёт…" } else { "▶ Воспроизвести" };
                                if ui.add_enabled(!busy && !playing, egui::Button::new(label)).clicked() {
                                    action = Some(Action::Replay(s.name.clone()));
                                }
                                if ui.add_enabled(!busy && !playing, egui::Button::new("Переименовать")).clicked() {
                                    let (base, _) = store::split_name(&s.name, s.mode);
                                    start_rename = Some((s.name.clone(), base.to_owned(), s.mode));
                                }
                                if ui.add_enabled(!busy, egui::Button::new("Удалить")).clicked() {
                                    request = Some(s.name.clone());
                                }
                            });
                            ui.end_row();
                        }
                    });
                });
            });
        if let Some(name) = request { self.request_delete(&name); }
        if let Some((name, base, mode)) = start_rename { self.renaming = Some((name, base)); self.rename_mode = mode; }
        if let Some((old, mut text)) = self.renaming.take() {
            let recording_now = live.is_some_and(|l| l.name == old);
            let mode = self.rename_mode;
            let checked = match &self.dir {
                Some(dir) => store::validate_new_name(dir, &old, &text, mode),
                None => Err("Папка записей недоступна".to_owned()),
            };
            let modal = egui::Modal::new("recording_rename".into()).show(ctx, |ui| {
                ui.set_width(420.0);
                ui.label(format!("Переименовать запись {old}"));
                ui.add_space(6.0);
                let mut submit = false;
                ui.horizontal(|ui| {
                    let edit = ui.add(egui::TextEdit::singleline(&mut text).desired_width(260.0));
                    if ui.memory(|m| m.focused().is_none()) { edit.request_focus(); }
                    // Enter ends editing in a single-line field.
                    if edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) { submit = true; }
                    ui.label(RichText::new(store::kind_suffix(mode)).monospace().weak());
                });
                match &checked {
                    Err(message) => { ui.label(RichText::new(message).color(Color32::from_rgb(255, 120, 110))); }
                    Ok(full) => { ui.label(RichText::new(format!("Новое имя: {full}")).weak()); }
                }
                ui.add_space(8.0);
                let mut choice = if submit { Some(true) } else { None };
                ui.horizontal(|ui| {
                    if ui.add_enabled(checked.is_ok(), egui::Button::new("Переименовать")).clicked() { choice = Some(true); }
                    if ui.button("Отмена").clicked() { choice = Some(false); }
                });
                choice
            });
            // Esc and a click on the dim backdrop cancel; an invalid name keeps the dialog open.
            match modal.inner {
                Some(true) if checked.is_ok() => { self.rename(&old, &text, recording_now); }
                Some(true) | None if !modal.should_close() => self.renaming = Some((old, text)),
                _ => {}
            }
        }
        if let Some(name) = self.confirm_delete.clone() {
            let modal = egui::Modal::new("recording_delete_confirm".into()).show(ctx, |ui| {
                ui.set_width(360.0);
                ui.label(format!("Удалить запись {name}? Файлы записи будут удалены безвозвратно."));
                ui.add_space(8.0);
                let mut choice = None;
                ui.horizontal(|ui| {
                    if ui.button("Удалить").clicked() { choice = Some(true); }
                    if ui.button("Отмена").clicked() { choice = Some(false); }
                });
                choice
            });
            // Esc and a click on the dim backdrop cancel.
            match modal.inner {
                Some(true) => { self.confirm_delete = None; action = Some(Action::Delete(name)); }
                Some(false) => self.cancel_delete(),
                None if modal.should_close() => self.cancel_delete(),
                None => {}
            }
        }
        action
    }
}
