//! Captions share playback signals; arrows follow world sources as the view turns.
use egui::{Align2, Color32, RichText};
use glam::Vec3;
use crate::{game::Game, tools::Tool, sound_events::SoundEvents};

const LIFETIME: f32 = 2.5;
const MAX_ROWS: usize = 8;
struct Caption { text: &'static str, position: Option<Vec3>, remaining: f32 }
#[derive(Default)]
pub struct Captions { rows: Vec<Caption> }

impl Captions {
    fn hear(&mut self, text: &'static str, position: Option<Vec3>) {
        if let Some(row) = self.rows.iter_mut().find(|row| row.text == text) {
            row.position = position;
            row.remaining = LIFETIME;
        } else {
            if self.rows.len() == MAX_ROWS { self.rows.remove(0); }
            self.rows.push(Caption { text, position, remaining: LIFETIME });
        }
    }

    pub fn update(&mut self, game: &Game, sound: &SoundEvents, moving: bool, active: bool, dt: f32) {
        if !active || game.graphics.sound_volume <= 0.0 { self.rows.clear(); return; }
        for row in &mut self.rows { row.remaining -= dt.max(0.0); }
        self.rows.retain(|row| row.remaining > 0.0);
        if sound.drill > 0.01 {
            let origins = game.machines.vibration_origins(game.player.feet);
            if sound.drill > 0.01 { self.hear("Работает бур", origins[0]); }
        }
        if sound.tool > 0.01 {
            self.hear(match game.tools.tool {
                Tool::Vacuum => "Работает пылесос",
                Tool::HandDrill => "Работает ручной бур",
                Tool::DrillVacuum => "Работает бур-пылесос",
                Tool::Build(_) | Tool::Rail(_) => "Строительство",
                _ => "Работает инструмент",
            }, None);
        }
        if sound.tool_contact > 0.0 {
            self.hear(if game.tools.tool_contact_kind == Tool::Pickaxe {
                "Удар молотка"
            } else if game.tools.last_tool_contact.is_some() {
                "Лопата копает"
            } else {
                "Песок ссыпается с лопаты"
            }, None);
        }
        if sound.impact > 0.0 { self.hear("Удар метеорита", game.meteors.last_impact.map(|event| event.0)); }
        if sound.dynamite > 0.0 { self.hear("Взрыв динамита", game.tools.last_blast.map(|event| event.0)); }
        if sound.suit_hit > 0.0 { self.hear("Обломки ударяют по скафандру", None); }
        if sound.jump > 0.0 { self.hear("Прыжок", None); }
        if sound.landing > 0.0 { self.hear("Приземление", None); }
        if sound.jetpack > 0.0 { self.hear("Тяга джетпака", None); }
        if moving && game.player.grounded && !game.player.noclip { self.hear("Шаги", None); }
    }

    pub fn draw(&self, ctx: &egui::Context, game: &Game) {
        let listener = game.player.eye(&game.world);
        let right = game.player.view_dir(&game.world).cross(game.player.up(&game.world)).normalize_or_zero();
        let _ = self.draw_at(ctx, listener, right);
    }

    fn draw_at(&self, ctx: &egui::Context, listener: Vec3, right: Vec3) -> Option<egui::Rect> {
        if self.rows.is_empty() { return None; }
        let lines: Vec<_> = self.rows.iter().map(|row| {
            let text = match direction(row.position, listener, right) {
                -1 => format!("◀  {}", row.text),
                1 => format!("{}  ▶", row.text),
                _ => row.text.to_owned(),
            };
            (text, (row.remaining / 0.65).clamp(0.0, 1.0))
        }).collect();
        let text_width = ctx.fonts_mut(|fonts| {
            lines.iter().map(|(text, _)| {
                fonts.layout_no_wrap(text.clone(), egui::FontId::proportional(15.0), Color32::WHITE).size().x
            }).fold(0.0_f32, f32::max).ceil()
        });
        Some(egui::Area::new("sound_captions".into())
            .anchor(Align2::RIGHT_BOTTOM, [-78.0, -96.0])
            .interactable(false)
            .show(ctx, |ui| {
                ui.set_width(text_width + 14.0);
                egui::Frame::new().fill(Color32::from_black_alpha(175)).inner_margin(7.0).show(ui, |ui| {
                    ui.set_width(text_width);
                    ui.with_layout(egui::Layout::top_down(egui::Align::Center), |ui| {
                        for (text, alpha) in lines {
                            ui.label(RichText::new(text).size(15.0).color(Color32::from_white_alpha((255.0 * alpha) as u8)));
                        }
                    });
                });
            }).response.rect)
    }
}

fn direction(source: Option<Vec3>, listener: Vec3, right: Vec3) -> i8 {
    let Some(source) = source else { return 0; };
    let side = (source - listener).normalize_or_zero().dot(right);
    if side < -0.2 { -1 } else if side > 0.2 { 1 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sound_caption_direction_follows_camera_and_own_sounds_have_no_arrow() {
        assert_eq!(direction(Some(Vec3::X * 10.0), Vec3::ZERO, Vec3::X), 1);
        assert_eq!(direction(Some(Vec3::X * 10.0), Vec3::ZERO, -Vec3::X), -1);
        assert_eq!(direction(Some(Vec3::Z * 10.0), Vec3::ZERO, Vec3::X), 0);
        assert_eq!(direction(None, Vec3::ZERO, Vec3::X), 0);
    }
    #[test]
    fn sound_captions_merge_repeated_sources_and_keep_bounded_rows() {
        let mut captions = Captions::default();
        captions.hear("Бур", Some(Vec3::X));
        captions.rows[0].remaining = 0.1;
        captions.hear("Бур", Some(Vec3::Z));
        assert_eq!(captions.rows.len(), 1);
        assert_eq!(captions.rows[0].remaining, LIFETIME);
        assert_eq!(captions.rows[0].position, Some(Vec3::Z));
        for label in ["1", "2", "3", "4", "5", "6", "7", "8", "9"] { captions.hear(label, None); }
        assert_eq!(captions.rows.len(), MAX_ROWS);
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    #[test]
    fn sound_caption_panel_fits_text_and_centers_each_line() {
        let ctx = egui::Context::default();
        let mut captions = Captions::default();
        captions.hear("Footsteps", None);
        captions.hear("Debris strikes the suit", None);
        let mut rect = None;
        let mut last = None;
        for _ in 0..3 {
            let mut output = ctx.run_ui(egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 720.0))),
                ..Default::default()
            }, |ui| { rect = captions.draw_at(ui.ctx(), Vec3::ZERO, Vec3::X); });
            output.textures_delta.clear();
            last = Some(output);
        }
        let panel = rect.unwrap();
        assert!(panel.width() < 260.0, "caption panel must fit its text: {panel:?}");
        assert!(panel.center().x > 900.0 && panel.center().y > 500.0);
        let mut texts = 0;
        for shape in last.unwrap().shapes {
            if let egui::Shape::Text(text) = shape.shape {
                let center = text.pos.x + text.galley.rect.center().x;
                assert!((center - panel.center().x).abs() < 2.0, "each line must be centered: text={center}, panel={panel:?}");
                texts += 1;
            }
        }
        assert_eq!(texts, 2);
    }
}
