use std::collections::{BTreeMap, VecDeque};

use egui::{Align2, Color32, RichText};
use vi_core::{MaterialId, MaterialRegistry};
use vi_machines::{Reward, RocketPhase, RocketStatus};
use vi_render::UploadStats;

use crate::game::{Game, MoonReport};
use crate::tools::Tool;

const MESSAGE_SECONDS: f32 = 3.5;
const FRAMETIME_GRAPH_MS: f32 = 50.0;
/// Hologram over the rocket: width in metres, and limits of its on-screen width in points.
const HOLOGRAM_WIDTH_M: f32 = 2.2;
const HOLOGRAM_MIN_PT: f32 = 150.0;
const HOLOGRAM_MAX_PT: f32 = 520.0;
/// Beyond this distance the hologram is not drawn, metres.
const HOLOGRAM_RANGE_M: f32 = 150.0;
/// Its emitter is the antenna tip, this far under the hologram's centre, metres.
const HOLOGRAM_EMITTER_BELOW_M: f32 = 0.9;
const HOLO: (u8, u8, u8) = (90, 230, 255);

/// UI-only state.
pub struct HudState {
    pub fps: f32,
    /// Measured simulation ticks per second.
    pub tps: f32,
    pub hardware: crate::hardware::HardwareStats,
    /// The adapter actually selected by the renderer, including its native API.
    pub gpu_name: String,
    pub cache: vi_render::CacheStats,
    message: Option<(String, f32)>,
    /// Rocket flights seen so far; a new one announces the payment.
    rocket_flights: Option<u32>,
}

/// Actions requested by clicking HUD widgets.
#[derive(Default)]
pub struct HudActions {
    pub select_tool: Option<Tool>,
    /// Resource selected in the backpack panel for pouring.
    pub select_resource: Option<MaterialId>,
    /// Reward card indices toggled by the player.
    pub reward_toggles: Vec<usize>,
    /// Close the contextual rocket menu.
    pub close_rocket_menu: bool,
}

impl HudState {
    pub fn new() -> Self {
        Self {
            fps: 0.0,
            tps: 0.0,
            hardware: Default::default(),
            gpu_name: String::new(),
            cache: Default::default(),
            message: None,
            rocket_flights: None,
        }
    }

    pub fn notify(&mut self, text: String, now: f32) {
        self.message = Some((text, now));
    }
}

fn swatch(ui: &mut egui::Ui, color: [f32; 3]) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
    let c: Color32 = egui::Rgba::from_rgb(color[0], color[1], color[2]).into();
    ui.painter().rect_filled(rect, 2.0, c);
}

fn cargo_list(
    ui: &mut egui::Ui,
    materials: &MaterialRegistry,
    items: &BTreeMap<MaterialId, u32>,
    selected: Option<MaterialId>,
) -> f64 {
    let mut total = 0.0;
    if items.is_empty() {
        ui.label(RichText::new("empty").weak());
    }
    for (&m, &n) in items {
        let mat = materials.get(m);
        let value = mat.price as f64 * n as f64;
        total += value;
        ui.horizontal(|ui| {
            swatch(ui, mat.color);
            let text = format!("{} ×{n}", mat.display_name);
            if selected == Some(m) {
                ui.label(RichText::new(format!("▶ {text}")).strong().color(Color32::from_rgb(255, 214, 64)));
            } else {
                ui.label(text);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("{value:.0} cr")).weak());
            });
        });
    }
    total
}

fn backpack_panel(ctx: &egui::Context, game: &Game, materials: &MaterialRegistry, actions: &mut HudActions) {
    if game.tools.backpack_level() == 0 && game.tools.backpack.is_empty() {
        return;
    }
    egui::Window::new("backpack")
        .title_bar(false)
        .resizable(false)
        .anchor(Align2::LEFT_TOP, [10.0, 10.0])
        .default_width(280.0)
        .show(ctx, |ui| {
            let heading = if game.tools.backpack_level() == 0 {
                "Vacuum cargo".to_string()
            } else {
                let level = game.tools.backpack_level() as usize - 1;
                format!("Backpack {}", ["I", "II", "III", "IV"][level])
            };
            ui.label(RichText::new(heading).strong());
            ui.label(RichText::new("Select a resource to pour · Alt+wheel also works").weak());
            if game.tools.backpack.is_empty() {
                ui.label(RichText::new("empty").weak());
            }
            for (&id, &amount) in &game.tools.backpack {
                let material = materials.get(id);
                let selected = game.tools.selected_material() == Some(id);
                ui.horizontal(|ui| {
                    swatch(ui, material.color);
                    if ui.selectable_label(selected, format!("{} ×{amount}", material.display_name)).clicked() {
                        actions.select_resource = Some(id);
                    }
                });
                ui.add(
                    egui::ProgressBar::new(amount as f32 / game.tools.backpack_capacity().max(1) as f32)
                        .desired_width(240.0)
                        .fill(egui::Rgba::from_rgb(material.color[0], material.color[1], material.color[2]).into()),
                );
            }
        });
}

/// Gravity, mass and spin of the moon; gets loud as the moon dies.
/// Rocket line of the cargo panel.
fn rocket_panel(ui: &mut egui::Ui, rocket: &RocketStatus, materials: &MaterialRegistry) {
    let text = match rocket.phase {
        RocketPhase::Loading => format!("Rocket · quota {}", rocket.quota),
        RocketPhase::Closing => "Rocket: quota loaded, closing bays".to_string(),
        RocketPhase::Countdown => format!("Rocket: lift-off in {:.0} s", rocket.seconds_left.ceil()),
        RocketPhase::Flight => format!("Rocket away: back in {:.0} s", rocket.seconds_left.ceil()),
        RocketPhase::Opening => "Rocket: landed, opening bays".to_string(),
    };
    ui.label(RichText::new(text).strong());
    if matches!(rocket.phase, RocketPhase::Loading | RocketPhase::Closing) {
        for requirement in &rocket.requirements {
            let material = materials.get(requirement.material);
            ui.label(format!("{} — {} / {} resources", material.display_name, requirement.loaded, requirement.required));
        }
        ui.label(RichText::new(format!("Cargo mass: {:.1} kg · value: {:.0} cr", rocket.loaded_kg, rocket.value)).weak());
    }
}

/// Accent colour of a card by branch: collecting, breaking, backpack, explosives, buildings.
fn card_accent(reward: Reward) -> Color32 {
    match reward.branch() {
        0 => Color32::from_rgb(255, 170, 60),
        1 => Color32::from_rgb(235, 90, 80),
        2 => Color32::from_rgb(110, 210, 120),
        3 => Color32::from_rgb(250, 215, 70),
        5 => Color32::from_rgb(180, 130, 240),
        _ => Color32::from_rgb(90, 200, 235),
    }
}

/// Filled bar of width `w` between two points of an icon.
fn icon_bar(p: &egui::Painter, a: egui::Pos2, b: egui::Pos2, w: f32, color: Color32) {
    let d = (b - a).normalized();
    let n = egui::vec2(-d.y, d.x) * (w * 0.5);
    p.add(egui::Shape::convex_polygon(vec![a + n, b + n, b - n, a - n], color, egui::Stroke::NONE));
}

/// Draws the icon of a reward inside the square of half-size `s` around `c`.
fn paint_icon(p: &egui::Painter, c: egui::Pos2, s: f32, reward: Reward, accent: Color32) {
    let pt = |x: f32, y: f32| c + egui::vec2(x, y) * s;
    let rect = |x0: f32, y0: f32, x1: f32, y1: f32| egui::Rect::from_min_max(pt(x0, y0), pt(x1, y1));
    let steel = Color32::from_rgb(200, 206, 216);
    let dark = Color32::from_rgb(70, 78, 92);
    let line = |w: f32| egui::Stroke::new(w, accent);
    match reward {
        Reward::Shovel => {
            icon_bar(p, pt(-0.85, 0.85), pt(0.1, -0.1), s * 0.16, dark);
            icon_bar(p, pt(-0.95, 0.75), pt(-0.7, 0.95), s * 0.12, steel);
            p.add(egui::Shape::convex_polygon(vec![pt(0.0, -0.2), pt(0.3, 0.1), pt(0.85, -0.45), pt(0.55, -0.85)], accent, egui::Stroke::new(2.0_f32, steel)));
        }
        Reward::Hammer => {
            icon_bar(p, pt(-0.75, 0.9), pt(0.2, -0.2), s * 0.16, dark);
            p.add(egui::Shape::convex_polygon(vec![pt(-0.1, -0.45), pt(0.3, -0.85), pt(0.95, -0.2), pt(0.55, 0.2)], accent, egui::Stroke::new(2.0_f32, steel)));
        }
        Reward::Vacuum => {
            p.rect_filled(rect(-0.8, -0.2, 0.15, 0.55), 6.0, steel);
            p.rect_filled(rect(0.15, 0.0, 0.9, 0.35), 3.0, accent);
            p.rect_filled(rect(0.8, -0.1, 0.95, 0.45), 2.0, dark);
            p.circle_filled(pt(-0.45, -0.5), s * 0.3, dark);
            p.circle_stroke(pt(-0.45, -0.5), s * 0.3, line(2.5));
            p.line_segment([pt(-0.3, 0.55), pt(-0.5, 0.85)], egui::Stroke::new(s * 0.14, dark));
        }
        Reward::Drill => {
            p.rect_filled(rect(-0.85, -0.3, 0.15, 0.35), 5.0, steel);
            p.rect_filled(rect(-0.7, -0.15, -0.2, 0.05), 2.0, accent);
            p.add(egui::Shape::convex_polygon(vec![pt(0.15, -0.3), pt(0.95, 0.02), pt(0.15, 0.35)], accent, egui::Stroke::new(2.0_f32, steel)));
            icon_bar(p, pt(-0.45, 0.3), pt(-0.45, 0.9), s * 0.2, dark);
        }
        Reward::Backpack => {
            p.rect_filled(rect(-0.6, -0.65, 0.6, 0.8), 10.0, accent);
            p.rect_filled(rect(-0.4, 0.05, 0.4, 0.55), 5.0, dark);
            p.line_segment([pt(-0.2, -0.65), pt(-0.2, -0.9)], egui::Stroke::new(s * 0.1, steel));
            p.line_segment([pt(0.2, -0.65), pt(0.2, -0.9)], egui::Stroke::new(s * 0.1, steel));
            p.line_segment([pt(-0.2, -0.9), pt(0.2, -0.9)], egui::Stroke::new(s * 0.1, steel));
            p.line_segment([pt(-0.6, -0.2), pt(0.6, -0.2)], egui::Stroke::new(2.0_f32, dark));
        }
        Reward::Jetpack => {
            p.rect_filled(rect(-0.6, -0.8, 0.6, 0.35), 10.0, steel);
            p.rect_filled(rect(-0.4, -0.55, 0.4, -0.15), 4.0, dark);
            for x in [-0.4f32, 0.4] {
                p.rect_filled(rect(x - 0.2, 0.35, x + 0.2, 0.55), 2.0, dark);
                p.add(egui::Shape::convex_polygon(vec![pt(x - 0.18, 0.55), pt(x + 0.18, 0.55), pt(x, 0.95)], accent, egui::Stroke::NONE));
            }
        }
        Reward::Dynamite => {
            for x in [-0.55f32, 0.0, 0.55] {
                p.rect_filled(rect(x - 0.22, -0.4, x + 0.22, 0.85), 3.0, accent);
                p.rect_filled(rect(x - 0.23, 0.05, x + 0.23, 0.3), 1.0, steel);
            }
            p.line_segment([pt(0.0, -0.4), pt(0.25, -0.75)], egui::Stroke::new(2.5_f32, steel));
            p.circle_filled(pt(0.3, -0.82), s * 0.13, Color32::from_rgb(255, 245, 160));
        }
        Reward::Building(kind) => match kind {
            vi_machines::MachineKind::Conveyor => {
                p.rect_filled(rect(-0.9, 0.0, 0.9, 0.5), s * 0.25, dark);
                p.circle_filled(pt(-0.7, 0.25), s * 0.3, steel);
                p.circle_filled(pt(0.7, 0.25), s * 0.3, steel);
                p.add(egui::Shape::convex_polygon(vec![pt(-0.5, -0.55), pt(0.1, -0.55), pt(0.1, -0.8), pt(0.7, -0.35), pt(0.1, 0.0), pt(0.1, -0.2), pt(-0.5, -0.2)], accent, egui::Stroke::NONE));
            }
            vi_machines::MachineKind::Elevator => {
                p.rect_stroke(rect(-0.45, -0.9, 0.45, 0.9), 4.0, line(3.0), egui::StrokeKind::Inside);
                p.add(egui::Shape::convex_polygon(vec![pt(0.0, -0.65), pt(0.3, -0.2), pt(0.1, -0.2), pt(0.1, 0.3), pt(-0.1, 0.3), pt(-0.1, -0.2), pt(-0.3, -0.2)], accent, egui::Stroke::NONE));
                p.rect_filled(rect(-0.28, 0.4, 0.28, 0.75), 3.0, steel);
            }
            vi_machines::MachineKind::Drill => {
                p.add(egui::Shape::convex_polygon(vec![pt(-0.65, 0.3), pt(0.65, 0.3), pt(0.0, -0.9)], Color32::TRANSPARENT, line(3.0)));
                p.line_segment([pt(-0.3, -0.2), pt(0.3, -0.2)], line(2.5));
                p.add(egui::Shape::convex_polygon(vec![pt(-0.3, 0.3), pt(0.3, 0.3), pt(0.0, 0.95)], steel, egui::Stroke::NONE));
            }
            vi_machines::MachineKind::FlyingDrill => {
                p.rect_filled(rect(-0.75, -0.55, 0.75, 0.05), 6.0, steel);
                p.rect_filled(rect(-0.35, -0.85, 0.35, -0.55), 4.0, accent);
                for x in [-0.5f32, 0.0, 0.5] {
                    p.add(egui::Shape::convex_polygon(vec![pt(x - 0.18, 0.12), pt(x + 0.18, 0.12), pt(x, 0.7 + 0.15 * x.abs())], accent, egui::Stroke::NONE));
                }
            }
            _ => {
                p.circle_filled(pt(0.0, 0.0), s * 0.3, accent);
                p.circle_stroke(pt(0.0, 0.0), s * 0.6, line(3.0));
                p.circle_stroke(pt(0.0, 0.0), s * 0.9, egui::Stroke::new(2.0_f32, accent.gamma_multiply(0.5)));
            }
        },
    }
}

/// One big reward card; returns true when it was clicked.
#[allow(clippy::too_many_arguments)]
fn reward_card(
    ui: &mut egui::Ui,
    info: &vi_machines::CardInfo,
    reward: Reward,
    selected: bool,
    enabled: bool,
) -> bool {
    let size = egui::vec2(232.0, 318.0);
    let (rect, response) = ui.allocate_exact_size(size, if enabled || selected { egui::Sense::click() } else { egui::Sense::hover() });
    let p = ui.painter_at(rect);
    let accent = card_accent(reward);
    let hovered = response.hovered() && (enabled || selected);
    let fill = if selected {
        Color32::from_rgb(24, 52, 66)
    } else if hovered {
        Color32::from_rgb(38, 46, 60)
    } else if enabled {
        Color32::from_rgb(28, 34, 46)
    } else {
        Color32::from_rgb(22, 25, 32)
    };
    p.rect_filled(rect, 12.0, fill);
    let border = if selected { egui::Stroke::new(3.0_f32, accent) } else { egui::Stroke::new(1.5_f32, accent.gamma_multiply(if enabled { 0.55 } else { 0.2 })) };
    p.rect_stroke(rect, 12.0, border, egui::StrokeKind::Inside);
    let dim = if enabled || selected { 1.0 } else { 0.4 };
    let centre = egui::pos2(rect.center().x, rect.top() + 82.0);
    p.circle_filled(centre, 58.0, Color32::from_rgb(14, 18, 26));
    p.circle_stroke(centre, 58.0, egui::Stroke::new(2.0_f32, accent.gamma_multiply(0.7 * dim)));
    paint_icon(&p, centre, 34.0, reward, accent.gamma_multiply(dim));
    p.text(
        egui::pos2(rect.center().x, rect.top() + 150.0),
        Align2::CENTER_TOP,
        &info.title,
        egui::FontId::proportional(22.0),
        Color32::WHITE.gamma_multiply(dim),
    );
    match info.level {
        Some(level) => {
            // Four pips: the ones up to the card's level are lit.
            for i in 0..4u8 {
                let x = rect.center().x + (i as f32 - 1.5) * 20.0;
                let pip = egui::Rect::from_center_size(egui::pos2(x, rect.top() + 190.0), egui::vec2(14.0, 8.0));
                let color = if i < level { accent } else { Color32::from_rgb(52, 58, 70) };
                p.rect_filled(pip, 2.0, color.gamma_multiply(dim));
            }
        }
        None => {
            p.text(
                egui::pos2(rect.center().x, rect.top() + 184.0),
                Align2::CENTER_TOP,
                "NEW BUILDING",
                egui::FontId::proportional(13.0),
                accent.gamma_multiply(dim),
            );
        }
    }
    let galley = p.layout(info.description.clone(), egui::FontId::proportional(15.0), Color32::from_gray(205).gamma_multiply(dim), size.x - 32.0);
    p.galley(egui::pos2(rect.left() + 16.0, rect.top() + 208.0), galley, Color32::WHITE);
    let (badge, badge_color) = if selected {
        ("SELECTED", accent)
    } else if enabled {
        ("SELECT", Color32::from_gray(150))
    } else {
        ("TWO CARDS CHOSEN", Color32::from_gray(90))
    };
    p.text(
        egui::pos2(rect.center().x, rect.bottom() - 26.0),
        Align2::CENTER_CENTER,
        badge,
        egui::FontId::proportional(14.0),
        badge_color,
    );
    response.clicked()
}

fn rocket_menu(ui: &mut egui::Ui, game: &Game, rocket: &RocketStatus, materials: &MaterialRegistry, actions: &mut HudActions) {
    let campaign = game.machines.campaign();
    let cfg = game.machines.progression();
    ui.label(RichText::new(format!("CARGO ROCKET  ·  QUOTA {}", rocket.quota)).strong().size(22.0));
    ui.add_space(4.0);
    ui.label(RichText::new("Current equipment").strong());
    egui::Grid::new("current_equipment_levels").num_columns(4).spacing([18.0, 5.0]).show(ui, |ui| {
        let equipment = [
            ("Hammer", campaign.hammer), ("Shovel", campaign.shovel),
            ("Hand drill", campaign.drill), ("Vacuum", campaign.vacuum),
            ("Backpack", campaign.backpack), ("Jetpack", campaign.jetpack),
            ("Dynamite", campaign.dynamite),
        ];
        for (index, (name, level)) in equipment.into_iter().enumerate() {
            ui.label(name);
            if level == 0 { ui.label(RichText::new("Not unlocked").weak()); }
            else { ui.label(RichText::new(format!("{} / IV", ["I", "II", "III", "IV"][(level - 1).min(3) as usize])).strong().color(Color32::LIGHT_GREEN)); }
            if index % 2 == 1 { ui.end_row(); }
        }
        ui.end_row();
    });
    ui.collapsing("Building unlocks", |ui| {
        for kind in vi_machines::MachineKind::ALL {
            if kind == vi_machines::MachineKind::Rocket { continue; }
            ui.label(format!("{}: {}", kind.display_name(), if campaign.unlocked(kind) { "Unlocked" } else { "Locked" }));
        }
    });
    if !campaign.parcels.is_empty() {
        ui.collapsing(format!("Awaiting pickup: {} items [E]", campaign.parcels.len()), |ui| {
            for parcel in &campaign.parcels { ui.label(parcel.label()); }
        });
    }
    ui.separator();
    ui.label(RichText::new("Load the required resources below and choose upgrades to launch.").weak());
    for requirement in &rocket.requirements {
        let material = materials.get(requirement.material);
        ui.horizontal(|ui| {
            swatch(ui, material.color);
            let fill = (requirement.loaded as f32 / requirement.required.max(1) as f32).clamp(0.0, 1.0);
            ui.add(
                egui::ProgressBar::new(fill)
                    .desired_width(520.0)
                    .text(format!("{} — {} / {}", material.display_name, requirement.loaded, requirement.required)),
            );
        });
    }
    ui.add_space(8.0);
    ui.separator();
    let needed = rocket.offers.len().min(2);
    if rocket.offers.is_empty() {
        ui.label("Every upgrade is unlocked. The rocket leaves as soon as the quota is aboard.");
    } else {
        ui.label(
            RichText::new(format!("Choose {needed} of {} upgrades ({} chosen)", rocket.offers.len(), rocket.selected_offers.len()))
                .strong()
                .size(17.0),
        );
        ui.add_space(6.0);
        let full = rocket.selected_offers.len() >= needed;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 14.0;
            for (index, &reward) in rocket.offers.iter().enumerate() {
                let selected = rocket.selected_offers.contains(&index);
                // A card shows the level it brings after the selected cards before it.
                let earlier: Vec<usize> = rocket.selected_offers.iter().copied().filter(|&i| i < index).collect();
                let info = campaign.card_info(reward, &earlier, cfg);
                if reward_card(ui, &info, reward, selected, !full) {
                    actions.reward_toggles.push(index);
                }
            }
        });
    }
    ui.add_space(6.0);
    if !rocket.selection_preview.is_empty() {
        ui.label(RichText::new(format!("Result: {}", rocket.selection_preview.join("  →  "))).color(Color32::from_rgb(170, 220, 255)));
    }
    if rocket.selected_offers.len() < needed {
        ui.label(RichText::new("The rocket waits for the remaining choice even when the cargo is full.").weak());
    } else {
        ui.label(RichText::new("Order placed: the rocket launches when every required resource is aboard.").color(Color32::LIGHT_GREEN));
    }
    ui.separator();
    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("Cargo: {:.1} kg · sale value {:.0} cr", rocket.loaded_kg, rocket.value)).weak());
        if ui.button("Close [E]").clicked() {
            actions.close_rocket_menu = true;
        }
    });
}

/// Vertical overload gauge of the jetpack, bottom right; only drawn once the jetpack is unlocked.
fn jetpack_gauge(ctx: &egui::Context, game: &Game) {
    if game.player.jetpack.is_none() {
        return;
    }
    let heat = game.player.jet_heat();
    let locked = game.player.jet_locked();
    egui::Area::new(egui::Id::new("jetpack"))
        .anchor(Align2::RIGHT_BOTTOM, [-14.0, -14.0])
        .show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.set_width(44.0);
                let color = if locked {
                    Color32::from_rgb(220, 60, 55)
                } else if heat > 0.7 {
                    Color32::from_rgb(240, 150, 50)
                } else if game.player.jetting() {
                    Color32::from_rgb(255, 200, 80)
                } else {
                    Color32::from_rgb(90, 200, 230)
                };
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new("JET").strong().size(13.0).color(if locked { color } else { Color32::from_gray(200) }));
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(26.0, 180.0), egui::Sense::hover());
                    let p = ui.painter_at(rect);
                    p.rect_filled(rect, 4.0, Color32::from_rgb(20, 24, 32));
                    let fill = egui::Rect::from_min_max(egui::pos2(rect.left(), rect.bottom() - rect.height() * heat), rect.max);
                    p.rect_filled(fill, 4.0, color);
                    p.rect_stroke(rect, 4.0, egui::Stroke::new(1.5_f32, Color32::from_gray(120)), egui::StrokeKind::Inside);
                    ui.label(RichText::new(format!("{:.0}%", heat * 100.0)).size(13.0).color(color));
                    if locked {
                        ui.label(RichText::new("HOT").strong().size(12.0).color(color));
                    }
                });
            });
        });
}

/// Fill of the selected collecting tool, bottom left. The count below the bar replaces the
/// old text readout in the toolbar and cargo panel.
fn tool_fill_gauge(ctx: &egui::Context, game: &Game) {
    let tool_fill = match game.tools.tool {
        Tool::Shovel => (
            game.tools.shovel_total() as f32 / game.tools.shovel_capacity().max(1) as f32,
            game.tools.shovel_total(),
        ).into(),
        Tool::Vacuum => Some((game.tools.backpack_fill(), game.tools.backpack_total())),
        _ => None,
    };
    if tool_fill.is_none() && (game.tools.backpack_level() == 0 || game.tools.backpack.is_empty()) {
        return;
    }
    egui::Area::new(egui::Id::new("tool_fill"))
        .anchor(Align2::LEFT_BOTTOM, [14.0, -14.0])
        .show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    if let Some((fill, count)) = tool_fill {
                        ui.set_width(44.0);
                        ui.vertical_centered(|ui| {
                            let (rect, _) = ui.allocate_exact_size(egui::vec2(26.0, 140.0), egui::Sense::hover());
                            let p = ui.painter_at(rect);
                            p.rect_filled(rect, 4.0, Color32::from_rgb(20, 24, 32));
                            let fill = egui::Rect::from_min_max(
                                egui::pos2(rect.left(), rect.bottom() - rect.height() * fill.clamp(0.0, 1.0)),
                                rect.max,
                            );
                            p.rect_filled(fill, 4.0, Color32::from_rgb(100, 190, 225));
                            p.rect_stroke(rect, 4.0, egui::Stroke::new(1.5_f32, Color32::from_gray(120)), egui::StrokeKind::Inside);
                            ui.label(RichText::new(count.to_string()).size(13.0));
                        });
                    }
                    if game.tools.backpack_level() > 0 {
                        ui.vertical(|ui| {
                            for (&material, &amount) in &game.tools.backpack {
                                let material = game.materials.get(material);
                                let color: Color32 = egui::Rgba::from_rgb(material.color[0], material.color[1], material.color[2]).into();
                                ui.add(
                                    egui::ProgressBar::new(amount as f32 / game.tools.backpack_capacity().max(1) as f32)
                                        .desired_width(180.0)
                                        .fill(color)
                                        .text(format!("{} · {amount}", material.display_name)),
                                );
                            }
                        });
                    }
                });
            });
        });
}

fn quota_fill(rocket: &RocketStatus) -> f32 {
    if rocket.requirements.is_empty() { return 1.0; }
    let (loaded, required) = rocket.requirements.iter().fold((0u64, 0u64), |(loaded, required), line| {
        (loaded + line.loaded.min(line.required) as u64, required + line.required as u64)
    });
    if required == 0 { 1.0 } else { loaded as f32 / required as f32 }
}

/// Screen point (points) of a world point and its distance along the view, metres; `None`
/// behind the camera.
pub(crate) fn project(ctx: &egui::Context, camera: &vi_render::Camera, p: glam::Vec3) -> Option<(egui::Pos2, f32)> {
    let screen = ctx.screen_rect();
    let forward = camera.forward.normalize();
    let right = forward.cross(camera.up).normalize();
    let up = right.cross(forward);
    let d = p - camera.position;
    let depth = d.dot(forward);
    if depth <= 1.0 {
        return None;
    }
    let tan = (camera.fov_y * 0.5).tan();
    let aspect = screen.width() / screen.height().max(1.0);
    let x = d.dot(right) / (depth * tan * aspect);
    let y = d.dot(up) / (depth * tan);
    let pos = screen.center() + egui::vec2(x * screen.width() * 0.5, -y * screen.height() * 0.5);
    Some((pos, depth * vi_core::units::WORLD_VOXEL_SIZE_M))
}

/// A screen-edge bearing also works when the launch site is behind the camera.
fn rocket_bearing(screen: egui::Rect, camera: &vi_render::Camera, target: glam::Vec3) -> (egui::Pos2, bool) {
    let forward = camera.forward.normalize();
    let right = forward.cross(camera.up).normalize();
    let up = right.cross(forward);
    let d = target - camera.position;
    let depth = d.dot(forward);
    let scale = screen.height() * 0.5 / (camera.fov_y * 0.5).tan();
    let offset = egui::vec2(d.dot(right), -d.dot(up)) * (scale / depth.abs().max(1.0));
    let bounds = screen.shrink2(egui::vec2(64.0, 64.0));
    let projected = screen.center() + offset;
    if depth > 1.0 && bounds.contains(projected) {
        return (projected, false);
    }
    let direction = if offset.length_sq() < 0.001 { egui::vec2(0.0, 1.0) } else { offset };
    let factor = (bounds.width().max(1.0) * 0.5 / direction.x.abs().max(0.001))
        .min(bounds.height().max(1.0) * 0.5 / direction.y.abs().max(0.001));
    (screen.center() + direction * factor, true)
}

/// Navigation stays anchored to the launch pad, including while the rocket is away.
fn rocket_beacon(ctx: &egui::Context, game: &Game) {
    let Some((origin, rotation)) = game.machines.rocket_placement() else { return };
    let camera = game.camera();
    let voxel_m = vi_core::units::WORLD_VOXEL_SIZE_M;
    let distance_m = origin.distance(camera.position) * voxel_m;
    if distance_m < 20.0 { return; }
    let target = origin + rotation * glam::Vec3::Y * (vi_machines::ROCKET_HEIGHT_M / voxel_m);
    if distance_m < HOLOGRAM_RANGE_M {
        let to = target - camera.position;
        let hidden = vi_world::raycast(&game.world, camera.position, to.normalize(), to.length())
            .is_some_and(|hit| hit.distance < to.length() - 4.0);
        if !hidden { return; }
    }
    let (center, edge) = rocket_bearing(ctx.screen_rect(), &camera, target);
    let color = Color32::from_rgb(HOLO.0, HOLO.1, HOLO.2);
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Background, egui::Id::new("rocket_beacon")));
    painter.circle_filled(center, 17.0, Color32::from_black_alpha(190));
    painter.circle_stroke(center, 17.0, egui::Stroke::new(2.0, color));
    // Rocket silhouette, independent of the installed font's symbol coverage.
    painter.add(egui::Shape::convex_polygon(vec![
        center + egui::vec2(0.0, -11.0), center + egui::vec2(5.0, -3.0),
        center + egui::vec2(5.0, 7.0), center + egui::vec2(-5.0, 7.0),
        center + egui::vec2(-5.0, -3.0),
    ], color, egui::Stroke::NONE));
    painter.line_segment([center + egui::vec2(0.0, 8.0), center + egui::vec2(0.0, 12.0)], egui::Stroke::new(2.0, color));
    if edge {
        let dir = (center - ctx.screen_rect().center()).normalized();
        let side = egui::vec2(-dir.y, dir.x);
        let tip = center + dir * 26.0;
        painter.line_segment([tip - dir * 6.0 + side * 5.0, tip], egui::Stroke::new(2.0, color));
        painter.line_segment([tip - dir * 6.0 - side * 5.0, tip], egui::Stroke::new(2.0, color));
    }
    painter.text(center + egui::vec2(0.0, 23.0), Align2::CENTER_TOP,
        format!("ROCKET · {distance_m:.0} m"), egui::FontId::proportional(13.0), Color32::WHITE);
}

/// Billboard over the rocket with the quota, always facing the camera. It fades out when the
/// bays shut and is hidden behind terrain.
fn rocket_hologram(ctx: &egui::Context, game: &Game, rocket: &RocketStatus) {
    if rocket.hologram <= 0.01 {
        return;
    }
    let camera = game.camera();
    let Some((center, distance_m)) = project(ctx, &camera, rocket.hologram_at) else { return };
    if distance_m > HOLOGRAM_RANGE_M {
        return;
    }
    let to = rocket.hologram_at - camera.position;
    if let Some(hit) = vi_world::raycast(&game.world, camera.position, to.normalize(), to.length()) {
        if hit.distance < to.length() - 4.0 {
            return;
        }
    }
    let screen = ctx.screen_rect();
    let points_per_m = screen.height() / (2.0 * (camera.fov_y * 0.5).tan() * distance_m);
    let width = (HOLOGRAM_WIDTH_M * points_per_m).clamp(HOLOGRAM_MIN_PT, HOLOGRAM_MAX_PT);
    let k = width / 260.0;
    let rect = egui::Rect::from_center_size(center, egui::vec2(width, (138.0 + rocket.requirements.len() as f32 * 20.0) * k));
    let a = rocket.hologram;
    let holo = |alpha: f32| Color32::from_rgba_unmultiplied(HOLO.0, HOLO.1, HOLO.2, (alpha * a * 255.0) as u8);
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Background, egui::Id::new("rocket_hologram")));

    // Projection cone from the antenna tip.
    let emitter = rocket.hologram_at - rocket.up * (HOLOGRAM_EMITTER_BELOW_M / vi_core::units::WORLD_VOXEL_SIZE_M);
    if let Some((tip, _)) = project(ctx, &camera, emitter) {
        painter.add(egui::Shape::convex_polygon(
            vec![tip, rect.right_bottom(), rect.left_bottom()],
            holo(0.08),
            egui::Stroke::NONE,
        ));
    }
    painter.rect(rect, 6.0 * k, holo(0.16), egui::Stroke::new(1.5 * k.max(0.7), holo(0.85)), egui::StrokeKind::Inside);
    // Scan lines.
    let mut y = rect.top() + 3.0 * k;
    while y < rect.bottom() {
        painter.line_segment([egui::pos2(rect.left() + 2.0, y), egui::pos2(rect.right() - 2.0, y)], egui::Stroke::new(1.0_f32, holo(0.06)));
        y += 4.0 * k.max(0.75);
    }
    let text = |pos: egui::Pos2, s: String, size: f32, alpha: f32| {
        painter.text(pos, Align2::CENTER_CENTER, s, egui::FontId::proportional(size * k), holo(alpha));
    };
    text(egui::pos2(center.x, rect.top() + 16.0 * k), "CARGO QUOTA".into(), 13.0, 0.8);
    let required: u64 = rocket.requirements.iter().map(|line| line.required as u64).sum();
    let loaded: u64 = rocket.requirements.iter().map(|line| line.loaded.min(line.required) as u64).sum();
    let choices_needed = rocket.offers.len().min(2);
    let label = match rocket.phase {
        RocketPhase::Opening => format!("DELIVERY  -  QUOTA {}", rocket.quota),
        RocketPhase::Closing => "PREPARING LAUNCH".into(),
        RocketPhase::Countdown => format!("LIFT-OFF IN {}", rocket.seconds_left.ceil() as u32),
        _ if loaded >= required && rocket.selected_offers.len() < choices_needed => "SELECT UPGRADES [E]".into(),
        _ => format!("{loaded} / {required} resources"),
    };
    text(egui::pos2(center.x, rect.top() + 42.0 * k), label, 20.0, 1.0);
    for (index, requirement) in rocket.requirements.iter().enumerate() {
        let material = game.world.materials().get(requirement.material);
        text(egui::pos2(center.x, rect.top() + (68.0 + index as f32 * 20.0) * k),
            format!("{}: {} / {}", material.display_name, requirement.loaded, requirement.required), 13.0, 0.95);
    }
    let rows_height = rocket.requirements.len() as f32 * 20.0;
    let bar = egui::Rect::from_min_size(
        egui::pos2(rect.left() + 16.0 * k, rect.top() + (82.0 + rows_height) * k),
        egui::vec2(width - 32.0 * k, 12.0 * k),
    );
    let fill = quota_fill(rocket);
    painter.rect_stroke(bar, 2.0 * k, egui::Stroke::new(1.0_f32, holo(0.8)), egui::StrokeKind::Inside);
    painter.rect_filled(
        egui::Rect::from_min_size(bar.min, egui::vec2(bar.width() * fill, bar.height())),
        2.0 * k,
        holo(0.55),
    );
    text(
        egui::pos2(center.x, rect.top() + (114.0 + rows_height) * k),
        format!("worth {:.0} cr   ·   flight {}", rocket.value, rocket.flights + 1),
        12.0,
        0.75,
    );
}

fn moon_lines(ui: &mut egui::Ui, moon: &MoonReport) {
    let weak = moon.gravity_fraction < 0.5;
    let gravity = format!(
        "Gravity: {:.2} m/s² ({:.0}% of surface gravity)",
        moon.gravity,
        moon.gravity_fraction * 100.0
    );
    ui.label(if weak {
        RichText::new(gravity).color(Color32::from_rgb(255, 190, 90))
    } else {
        RichText::new(gravity)
    });
    ui.label(format!(
        "Moon mass remaining: {:.4}%",
        moon.mass_fraction * 100.0
    ));
    ui.label(format!(
        "Mass shipped off-world: {:.0} t",
        moon.shipped_tonnes
    ));
    let lock = if (moon.spin_ratio - 1.0).abs() < 1e-3 {
        "locked to Earth".to_string()
    } else {
        format!("{:.3}× orbital rate", moon.spin_ratio)
    };
    ui.label(format!(
        "Spin period: {:.2} days per turn ({lock})",
        moon.spin_period_days
    ));
    ui.label(format!("Gravity tilt: {:.1}°", moon.tilt_deg));
    ui.label(format!("Gravity generators: {}", moon.generators));
    ui.label(format!("Grains in flight: {}", moon.grains));
}

fn frametime_graph(ui: &mut egui::Ui, history_ms: &VecDeque<f32>) {
    ui.label(RichText::new("Frame time history · 0–50 ms · 120 frames").strong());
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width().min(280.0), 76.0 * (ui.text_style_height(&egui::TextStyle::Body) / 15.0)), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 2.0, Color32::from_gray(24));
    let threshold_y = rect.bottom() - (16.67 / FRAMETIME_GRAPH_MS) * rect.height();
    painter.line_segment(
        [
            egui::pos2(rect.left(), threshold_y),
            egui::pos2(rect.right(), threshold_y),
        ],
        egui::Stroke::new(1.0_f32, Color32::from_rgb(100, 110, 85)),
    );
    painter.text(
        egui::pos2(rect.right() - 3.0, threshold_y - 2.0),
        Align2::RIGHT_BOTTOM,
        "16.7 ms",
        egui::FontId::monospace(9.0),
        Color32::LIGHT_GREEN,
    );
    if history_ms.len() < 2 {
        return;
    }
    let points: Vec<_> = history_ms
        .iter()
        .enumerate()
        .map(|(index, &ms)| {
            let x = rect.left() + index as f32 / (history_ms.len() - 1) as f32 * rect.width();
            let y = rect.bottom() - (ms / FRAMETIME_GRAPH_MS).clamp(0.0, 1.0) * rect.height();
            egui::pos2(x, y)
        })
        .collect();
    painter.add(egui::Shape::line(
        points,
        egui::Stroke::new(1.5_f32, Color32::from_rgb(110, 195, 255)),
    ));
}

fn camera_debug(ui: &mut egui::Ui, game: &Game, grabbed: bool) {
    let camera = game.camera();
    let frame = crate::scene::SurfaceFrame::at(camera.up);
    let forward = camera.forward.normalize_or_zero();
    let yaw = forward.dot(frame.east).atan2(forward.dot(frame.north))
        .to_degrees().rem_euclid(360.0);
    let pitch = forward.dot(frame.up).clamp(-1.0, 1.0).asin().to_degrees();
    ui.label(RichText::new("Camera").strong());
    ui.label("Position (world voxels)");
    ui.monospace(format!(
        "X: {:.6}\nY: {:.6}\nZ: {:.6}",
        camera.position.x, camera.position.y, camera.position.z,
    ));
    ui.monospace(format!("Yaw: {yaw:.6}°\nPitch: {pitch:.6}°"))
        .on_hover_text("Angles in the local tangent frame. Positive pitch looks up; positive yaw turns east.");
    ui.monospace(format!("FOV: {:.6}°", camera.fov_y.to_degrees()));
    let copy_shortcut = grabbed && ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::F6));
    if ui.button("Copy camera pose [F6]").on_hover_text("Copy exact camera vectors and render settings. F6 also works while the mouse is captured.").clicked() || copy_shortcut {
        // Debug formatting preserves the f32 values needed to reproduce roundoff bugs.
        ui.ctx().copy_text(format!(
            "Camera position: world voxels\nYaw (local): {yaw:.9} deg\nPitch (local): {pitch:.9} deg\n{camera:#?}\nRender scale: {}\nProgressive block: {}\nShadows: {}\nRay cost view: {}",
            game.graphics.render_scale,
            game.graphics.progressive,
            crate::graphics::shadow_name(game.graphics.shadows),
            game.graphics.ray_cost,
        ));
    }
}

pub fn draw(
    ctx: &egui::Context,
    game: &Game,
    hud: &mut HudState,
    upload: UploadStats,
    grabbed: bool,
    generating: Option<&str>,
    show_debug: bool,
    frametimes_ms: &VecDeque<f32>,
) -> HudActions {
    crate::suction::draw(ctx, game);
    let mut actions = HudActions::default();
    let materials = game.materials.clone();

    if show_debug {
        // Reserve two stable columns and scale typography to fit the viewport.
        let available = ctx.screen_rect().size() - egui::vec2(32.0, 32.0);
        let scale = (available.x / 1120.0).min(available.y / 820.0).min(1.0).max(0.1);
        egui::Window::new("debug [F3]")
            .title_bar(false)
            .resizable(false)
            .anchor(Align2::LEFT_TOP, [10.0, 10.0])
            .fixed_size(egui::vec2(1120.0 * scale, 800.0 * scale))
            .scroll(false)
            .frame(egui::Frame::window(&ctx.style()).fill(Color32::from_black_alpha(150)))
            .show(ctx, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                for font in ui.style_mut().text_styles.values_mut() {
                    font.size *= scale;
                }
                ui.spacing_mut().item_spacing *= scale;
                ui.columns(2, |columns| {
                    let (left, right) = columns.split_at_mut(1);
                    let ui = &mut left[0];
                    camera_debug(ui, game, grabbed);
                    ui.separator();
                    ui.label(RichText::new("Performance").strong());
                    ui.label(format!("Frame rate: {:.1} FPS", hud.fps));
                    ui.label(format!(
                        "Frame time: {:.2} ms",
                        frametimes_ms.back().copied().unwrap_or(0.0)
                    ));
                    ui.label(format!(
                        "Simulation rate: {:.1} / {:.0} TPS",
                        hud.tps,
                        crate::game::SIM_HZ
                    ));
                    frametime_graph(ui, frametimes_ms);
                    ui.separator();
                    ui.label(RichText::new("Hardware · 1 s samples").strong());
                    let hardware = &hud.hardware;
                    let load = |value: Option<f32>| match value {
                        Some(value) => format!("{value:.1}%"),
                        None if !hardware.sampled => "sampling…".into(),
                        None => "unavailable".into(),
                    };
                    ui.label(format!("CPU: {}", hardware.cpu_name));
                    ui.label(format!("Logical CPUs available: {}", hardware.logical_cpus));
                    ui.label(format!("CPU system load: {}", load(hardware.cpu_system)));
                    ui.label(format!("CPU game load: {}", load(hardware.cpu_game)))
                        .on_hover_text("Share of total CPU capacity used by all game threads; 100% means all logical CPUs are busy.");
                    ui.label(format!("GPU: {}", hud.gpu_name));
                    ui.label(format!("GPU game load: {}", load(hardware.gpu_game)))
                        .on_hover_text("Utilization of this game's busiest GPU engine (3D, compute or copy). Engines are not added together. Windows counter; unavailable when the driver does not expose it.");
                    ui.separator();
                    ui.label(RichText::new("Simulation").strong());
                    ui.label(format!(
                        "Simulation tick time: {:.2} ms",
                        game.sim.stats.tick_ms
                    ));
                    ui.label(format!(
                        "Active simulation chunks: {}",
                        game.sim.stats.active_bricks
                    ));
                    ui.label(format!(
                        "Deferred simulation chunks: {}",
                        game.sim.stats.deferred_bricks
                    ));
                    ui.separator();
                    let ui = &mut right[0];
                    ui.label(RichText::new("Rendering").strong());
                    ui.label(format!("VSync: {}", if game.graphics.vsync { "on" } else { "off" }));
                    {
                        ui.label(if game.graphics.fps_limit == 0 {
                            "Frame limit: off".to_string()
                        } else {
                            format!("Frame limit: {} FPS", game.graphics.fps_limit)
                    });
                }
                ui.label(format!("Render scale: {:.0}%", game.graphics.render_scale * 100.0));
                ui.label(format!("Shadows: {}", crate::graphics::shadow_name(game.graphics.shadows)));
                ui.label(format!("Render mode: {}",if game.graphics.progressive==1 {"Standard"} else {"Cached Progressive"}));
                ui.label(format!("GI: {}",if game.graphics.gi {"On"} else {"Off"}));
                {
                    let c=hud.cache;
                    ui.label(format!("Primary rays: {} / {}; reused {}; max age {} frames",c.primary_rays,c.pixels,c.reused,c.max_age));
                    ui.label(format!("Geometry + caches: {:.2} ms / 8 ms; GI: {:.2} ms / 2 ms",c.geometry_ms,c.gi_ms));
                    ui.label(format!("Clipmap updated texels: {}; GI rays: {}; GI age {} frames",c.clipmap_texels,c.gi_rays,c.gi_age));
                    ui.label(if c.timestamps { "GPU timers: available" } else { "GPU timers unavailable; fixed four-frame refresh" });
                }
                ui.label(format!(
                    "Ray cost view: {}",
                    if game.graphics.ray_cost { "on" } else { "off" }
                ));
                ui.label("Green: exact voxels; blue: far field; red: missed");
                ui.label("Brighter pixels: more traversal steps");
                ui.label(format!(
                    "GPU regions in use: {} / {}",
                    upload.bricks_in_use, upload.brick_capacity
                ));
                ui.label(format!("Chunk uploads this frame: {}", upload.chunks));
                ui.label(format!("Region uploads this frame: {}", upload.bricks));
                ui.separator();
                ui.label(RichText::new("Player and moon").strong());
                let depth = game.depth_m(game.player.feet);
                let mode = if game.player.noclip {
                    "fly"
                } else if game.player.grounded {
                    "walking"
                } else {
                    "airborne"
                };
                ui.label(format!("Movement mode: {mode}"));
                if depth > 0.5 {
                    ui.label(format!("Depth below surface: {depth:.1} m"));
                } else {
                    let limit_m = (game.world.boundary_radius() - game.world.radius())
                        * vi_core::units::WORLD_VOXEL_SIZE_M;
                    if -depth > limit_m * 0.5 {
                        ui.label(format!("Altitude: {:.1} m / {limit_m:.0} m max", -depth));
                    } else {
                        ui.label(format!("Altitude: {:.1} m", -depth));
                    }
                }
                if game.paused {
                    ui.label(RichText::new("Simulation state: Paused [P]").color(Color32::YELLOW));
                } else {
                    ui.label("Simulation state: Running");
                }
                {
                    let text = generating.unwrap_or("complete");
                    ui.label(
                        RichText::new(format!("Loading: {text}"))
                            .color(Color32::from_rgb(150, 220, 150)),
                    );
                }
                moon_lines(ui, &game.moon_report());
                });
            });
    }

    // Keep the aimed-at object visible even when the debug panel is hidden.
    if let Some(hit) = game.target {
        egui::Area::new(egui::Id::new("target_info"))
            .anchor(Align2::CENTER_TOP, [0.0, 10.0])
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    let mat = materials.get(hit.material);
                    ui.label(RichText::new("Aimed object").weak());
                    ui.horizontal(|ui| {
                        swatch(ui, mat.color);
                        ui.label(RichText::new(&mat.display_name).strong());
                    });
                    if let Some(desc) = game.machines.describe(&game.world, hit.cell) {
                        ui.label(desc);
                    } else {
                        let tier = if mat.hardness > crate::tools::HAND_DRILL_MAX_HARDNESS
                            && mat.state == vi_core::MaterialState::Solid
                        {
                            "  (needs Drill rig)"
                        } else {
                            ""
                        };
                        ui.label(format!(
                            "{:?}  density {:.1}  hardness {:.1}{tier}  price {:.0} cr",
                            mat.state, mat.density, mat.hardness, mat.price
                        ));
                        ui.label(format!(
                            "{:.1} m below surface",
                            game.depth_m(hit.cell.as_vec3() + glam::Vec3::splat(0.5))
                        ));
                    }
                });
            });
    }

    backpack_panel(ctx, game, &materials, &mut actions);

    egui::Window::new("cargo")
        .title_bar(false)
        .resizable(false)
        .anchor(Align2::RIGHT_TOP, [-10.0, 10.0])
        .default_width(260.0)
        .show(ctx, |ui| {
            ui.label(
                RichText::new(format!("Credits: {:.0}", game.machines.credits))
                    .strong()
                    .size(18.0),
            );
            ui.separator();
            if let Some(rocket) = game.machines.rocket() {
                ui.separator();
                rocket_panel(ui, &rocket, &materials);
                if rocket.phase == RocketPhase::Loading || rocket.phase == RocketPhase::Closing {
                    cargo_list(ui, &materials, &game.machines.rocket_contents(), None);
                }
            }
        });

    if game.rocket_menu_open {
        if let Some(rocket) = game.machines.rocket() {
            egui::Window::new("Cargo rocket")
                .vscroll(true)
                .max_height((ctx.screen_rect().height() - 40.0).max(200.0))
                .default_height((ctx.screen_rect().height() - 80.0).max(200.0))
                .title_bar(false)
                .frame(egui::Frame::window(&ctx.style()).fill(Color32::from_rgb(15, 19, 27)).inner_margin(16.0))
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| rocket_menu(ui, game, &rocket, &materials, &mut actions));
        }
    }

    jetpack_gauge(ctx, game);
    tool_fill_gauge(ctx, game);

    egui::Area::new(egui::Id::new("toolbar")).anchor(Align2::CENTER_BOTTOM, [0.0, -12.0]).show(ctx, |ui| {
        egui::Frame::popup(ui.style()).show(ui, |ui| {
            ui.horizontal(|ui| {
                let menu = if game.tools.build_menu { "Build [Tab]" } else { "Tools [Tab]" };
                ui.label(RichText::new(menu).strong());
                for (i, tool) in game.tools.tool_bar().into_iter().enumerate() {
                    let key = (i + 1) % 10;
                    let text = format!("{key} {}", tool.label());
                    if ui.add(egui::Button::new(text).selected(game.tools.tool == tool)).clicked() {
                        actions.select_tool = Some(tool);
                    }
                }
            });
            let hint = match game.tools.tool {
                Tool::Empty => "Hands are empty: press a slot key to take a tool".to_string(),
                Tool::HandDrill => "LMB: drill rock and eject chips".to_string(),
                Tool::Hammer => "Hold LMB: swing the hammer and knock chips out of rock".to_string(),
                Tool::Shovel => "Hold LMB: scoop one portion onto the blade   RMB: pour it out   load stays on the blade when switching tools".to_string(),
                Tool::Vacuum => "Hold LMB: suck loose matter (releasing drops what is still flying)   RMB: blow out the selected resource   Alt+wheel: choose resource".to_string(),
                Tool::Dynamite => format!(
                    "LMB: throw a charge of level {} (blasts rock up to basalt after the fuse)   burning: {}",
                    game.tools.tool_level(Tool::Dynamite),
                    game.tools.dynamites.len()
                ),
                Tool::Build(vi_machines::MachineKind::Block) => {
                    "LMB: a block   hold and drag over the ground: a platform   drag upwards: a column".to_string()
                }
                Tool::Build(vi_machines::MachineKind::Conveyor) => {
                    "Hold LMB and drag: a row of belts running the way you drag   RMB on a belt side: open/close its wall".to_string()
                }
                Tool::Build(vi_machines::MachineKind::Elevator) => format!(
                    "Drag up: an elevator that tall (3 blocks or more)   click: {:.1} m (Ctrl+wheel)   feed any block's side, the head throws out its front",
                    game.tools.elevator_height_m
                ),
                Tool::Build(vi_machines::MachineKind::FlyingDrill) => format!(
                    "LMB: build   thruster-held: {:.0}% of a grounded rig at full gravity, but never loses grip",
                    vi_machines::HOVER_DRILL_EFFICIENCY * 100.0
                ),
                Tool::Build(vi_machines::MachineKind::GravityGenerator) => format!(
                    "LMB: build   {:.2} m/s² towards its base within {:.0} m: holds rubble, machines and cargo",
                    vi_machines::GENERATOR_STRENGTH,
                    vi_machines::GENERATOR_RADIUS_M
                ),
                Tool::Build(_) => "LMB: build   hold and drag: a row".to_string(),
            };
            ui.label(RichText::new(hint).weak());
            if game.tools.build_menu {
                ui.label(RichText::new("Hold F: select whole blocks on the starting block's grid; release to remove").weak());
            }
            if matches!(game.tools.tool, Tool::Build(_)) {
                ui.label(RichText::new("Start freely; drag beside a block to align the whole row to its grid").weak());
                let r = game.tools.adjust_degrees();
                ui.label(
                    RichText::new(format!(
                        "Rotate: Q/E or Left/Right yaw {:.0}°   Alt+Q/E or Up/Down pitch {:.0}°   Ctrl+wheel roll {:.0}°   Alt+arrows: 5° steps (90° beside a grid)   G: reset",
                        r.x, r.y, r.z
                    ))
                    .weak(),
                );
            }
        });
    });

    if !game.rocket_menu_open && game.aimed_reward().is_some() {
        egui::Area::new(egui::Id::new("reward_hint"))
            .anchor(Align2::CENTER_CENTER, [0.0, 28.0])
            .show(ctx, |ui| {
                if let Some((_, title)) = game.aimed_reward() {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.label(RichText::new(format!("[E] Pick up {title}")).strong().color(Color32::WHITE));
                    });
                }
            });
    } else if !game.rocket_menu_open && game.rocket_in_reach() {
        egui::Area::new(egui::Id::new("rocket_hint"))
            .anchor(Align2::CENTER_CENTER, [0.0, 28.0])
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.label(RichText::new("[E] Rocket cargo").strong().color(Color32::WHITE));
                });
            });
    }

    // Row readout under the crosshair while building.
    if let Tool::Build(kind) = game.tools.tool {
        let readout = game.build_plan().map(|plan| {
            let line = plan.line;
            let blocks = line.count;
            let text = match kind {
                vi_machines::MachineKind::Elevator if line.step.y != 0 && blocks > 1 => {
                    format!("Elevator {:.1} m", blocks as f32 * vi_machines::BLOCK_M)
                }
                _ if line.rows > 1 => {
                    format!("{} {blocks} x {}   (release to build)", kind.display_name(), line.rows)
                }
                _ if blocks > 1 => {
                    format!("{} x {blocks}   (release to build)", kind.display_name())
                }
                vi_machines::MachineKind::Elevator => format!(
                    "Elevator {:.1} m   (Ctrl + wheel ±0.5 m)",
                    game.tools.elevator_height_m
                ),
                _ => kind.display_name().to_string(),
            };
            let cost = game.machines.line_cost(&line);
            (text, plan.grid_aligned, cost)
        });
        if let Some((text, grid_aligned, cost)) = readout {
            egui::Area::new(egui::Id::new("build_size"))
                .anchor(Align2::CENTER_CENTER, [0.0, 28.0])
                .show(ctx, |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.label(RichText::new(text).strong().color(Color32::WHITE));
                        let affordable = cost <= game.machines.credits;
                        let colour = if affordable { Color32::LIGHT_GREEN } else { Color32::LIGHT_RED };
                        let note = if !game.machines.building_unlocked(kind) {
                            " (locked)"
                        } else if !affordable {
                            " (not enough credits)"
                        } else {
                            ""
                        };
                        ui.label(RichText::new(format!("Cost: {cost:.0} cr{note}")).color(colour));
                        if grid_aligned {
                            ui.label(RichText::new("Grid aligned").color(Color32::LIGHT_GREEN));
                        } else {
                            ui.label(RichText::new("Free placement").weak());
                        }
                    });
                });
        }
    }

    if let Some(rocket) = game.machines.rocket() {
        if hud.rocket_flights.is_some_and(|seen| rocket.flights > seen) {
            hud.notify(
                format!(
                    "Rocket is back: +{:.0} cr for the cargo. Quota {} is ready",
                    rocket.last_payment, rocket.quota
                ),
                game.time,
            );
        }
        hud.rocket_flights = Some(rocket.flights);
        if !game.rocket_menu_open {
            rocket_hologram(ctx, game, &rocket);
            rocket_beacon(ctx, game);
        }
    }

    // The app clears the message after each frame, so any message here is a new event.
    if let Some(text) = game.tools.message.clone() {
        hud.notify(text, game.time);
    }
    if let Some((text, at)) = &hud.message {
        if game.time - at < MESSAGE_SECONDS {
            egui::Area::new(egui::Id::new("message"))
                .anchor(Align2::CENTER_BOTTOM, [0.0, -90.0])
                .show(ctx, |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.label(RichText::new(text).color(Color32::from_rgb(255, 220, 120)));
                    });
                });
        }
    }

    if generating.is_some() {
        // A small dotted spinner replaces the crosshair while a world is loading.
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("loading spinner"),
        ));
        let c = ctx.screen_rect().center();
        let time = ctx.input(|input| input.time) as f32;
        let rotation = time * 3.0;
        for i in 0..12 {
            let trail = i as f32 / 12.0;
            let angle = rotation - trail * std::f32::consts::TAU;
            let point = c + egui::vec2(angle.cos(), angle.sin()) * 9.0;
            let alpha = (55.0 + 200.0 * (1.0 - trail)) as u8;
            let radius = 0.9 + 0.7 * (1.0 - trail);
            painter.circle_filled(point, radius, Color32::from_white_alpha(alpha));
        }
    } else if grabbed {
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("crosshair"),
        ));
        let c = ctx.screen_rect().center();
        let stroke = egui::Stroke::new(1.5_f32, Color32::from_white_alpha(220));
        painter.line_segment([c - egui::vec2(8.0, 0.0), c + egui::vec2(8.0, 0.0)], stroke);
        painter.line_segment([c - egui::vec2(0.0, 8.0), c + egui::vec2(0.0, 8.0)], stroke);
    }

    actions
}
