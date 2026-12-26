mod production;

use std::collections::{BTreeMap, VecDeque};

use egui::{Align2, Color32, RichText};
use vi_core::{MaterialId, MaterialRegistry};
use vi_machines::{progression::CreditProgress, research::ResearchProject};
use vi_machines::{MachineKind, Reward, RocketPhase, RocketStatus};
use vi_render::UploadStats;

use crate::game::{Game, MoonReport};
use crate::tools::{CarrySlot, InventoryAction, Tool};
use crate::tutorial::Step;

const MESSAGE_SECONDS: f32 = 3.5;
const FRAMETIME_GRAPH_MS: f32 = 50.0;
/// Hologram width in metres, and limits of its on-screen width in points.
const HOLOGRAM_WIDTH_M: f32 = 2.2;
const HOLOGRAM_MIN_PT: f32 = 150.0;
const HOLOGRAM_MAX_PT: f32 = 520.0;
/// Beyond this distance the hologram is not drawn, metres.
const HOLOGRAM_RANGE_M: f32 = 20.0;
const HOLOGRAM_ORBIT_M: f32 = vi_machines::ROCKET_HALF_M + 0.35;
const CAPSULE_HOLOGRAM_HEIGHT_M: f32 = 3.1;
const CAPSULE_HOLOGRAM_WIDTH_M: f32 = 1.35;
const CAPSULE_HOLOGRAM_NEAR_M: f32 = vi_core::units::WORLD_VOXEL_SIZE_M;
const HOLO: (u8, u8, u8) = (90, 230, 255);

/// Fixed inner widths (egui points) of the rocket and machine inventory windows.
const ROCKET_MENU_WIDTH: f32 = 760.0;
const MACHINE_MENU_WIDTH: f32 = 620.0;

/// Three significant digits, using familiar English suffixes for large values.
fn compact_number(value: f64) -> String {
    if !value.is_finite() { return value.to_string(); }
    if value == 0.0 { return "0".into(); }
    const SUFFIXES: [&str; 7] = ["", "K", "M", "B", "T", "P", "E"];
    let mut scaled = value;
    let mut suffix = 0;
    while scaled.abs() >= 1000.0 && suffix + 1 < SUFFIXES.len() {
        scaled /= 1000.0;
        suffix += 1;
    }
    let precision = (2 - scaled.abs().log10().floor() as i32).clamp(0, 15) as usize;
    let mut text = format!("{scaled:.precision$}");
    if text.contains('.') { text = text.trim_end_matches('0').trim_end_matches('.').to_owned(); }
    if text.parse::<f64>().is_ok_and(|n| n.abs() >= 1000.0) && suffix + 1 < SUFFIXES.len() {
        return format!("{}{}", if value < 0.0 { "-1" } else { "1" }, SUFFIXES[suffix + 1]);
    }
    format!("{text}{}", SUFFIXES[suffix])
}

/// Shorten numeric values embedded in messages supplied by gameplay systems.
fn compact_text(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if !ch.is_ascii_digit() {
            result.push(ch);
            continue;
        }
        let mut number = String::from(ch);
        while chars.peek().is_some_and(|c| c.is_ascii_digit()) { number.push(chars.next().unwrap()); }
        if chars.peek() == Some(&'.') {
            let mut lookahead = chars.clone();
            lookahead.next();
            if lookahead.peek().is_some_and(|c| c.is_ascii_digit()) {
                number.push(chars.next().unwrap());
                while chars.peek().is_some_and(|c| c.is_ascii_digit()) { number.push(chars.next().unwrap()); }
            }
        }
        if let Ok(value) = number.parse::<f64>() { result.push_str(&compact_number(value)); }
        else { result.push_str(&number); }
    }
    result
}

/// UI-only state.
type ResearchPin = Option<(ResearchProject, u8)>;

pub struct HudState {
    pinned: ResearchPin,
    pub debug_view: &'static str,
    pub fps: f32,
    pub sound_captions: crate::sound_captions::Captions,
    /// Measured simulation ticks per second.
    pub tps: f32,
    pub hardware: crate::hardware::HardwareStats,
    /// The adapter actually selected by the renderer, including its native API.
    pub gpu_name: String,
    /// Native graphics API and device type of the selected adapter.
    pub gpu_api: String,
    pub gpu_driver: String,
    /// Refresh rate of the monitor showing the window, sampled while F3 is open.
    pub display_hz: Option<f32>,
    pub cache: vi_render::CacheStats,
    pub upload_prep: vi_render::UploadPrepTimes,
    pub upload_detail: UploadStats,
    /// Draw ranges in force during the last frame, voxels.
    pub ranges: vi_render::RangeReport,
    pub rt_build: vi_render::RtBuildStats,
    /// Keyboard-selected F3 page; independent of the F4 system overlay.
    pub perf_page: crate::perf_view::PerfPage,
    /// Averages published a few times per second while F3 is open.
    pub perf: crate::profiling::PerfSnapshot,
    /// Camera, rendering and moon details next to the performance window.
    pub show_details: bool,
    message: Option<(String, f32)>,
    /// Rocket flights seen so far; a new one announces the payment.
    rocket_flights: Option<u32>,
    transfer_step: u32,
    /// Store of the player that building panels move material to and from.
    transfer_slot: CarrySlot,
    sort_player_by_count: bool,
    sort_object_by_count: bool,
}

/// Actions requested by clicking HUD widgets.
#[derive(Default)]
pub struct HudActions {
    pub select_tool: Option<Tool>,
    pub close_build_menu: bool,
    /// Resource selected in the backpack panel for pouring.
    pub select_resource: Option<MaterialId>,
    /// Reward card indices toggled by the player.
    pub reward_toggles: Vec<usize>,
    /// Close the contextual rocket menu.
    pub close_rocket_menu: bool,
    /// The player asked to end the active tutorial.
    pub skip_tutorial: bool,
    pub(crate) inventory_actions: Vec<crate::tools::InventoryAction>,
}

struct ResearchObjective {
    title: String,
    detail: String,
    resource: String,
    progress: f32,
    effect: String,
}

fn research_project_info(project: ResearchProject, next: u8) -> (&'static str, String) {
    use ResearchProject as R;
    match project {
        R::Building(kind) => (building_name(kind), machine_description(kind).to_owned()),
        R::Drone => ("Дрон", format!("МУЛ сразу собирает сыпучие материалы и вмещает {} ед.", crate::drone::Drone::capacity(0))),
        R::DroneSuction => ("Сбор", "МУЛ чаще ищет сыпучие материалы поблизости.".to_owned()),
        R::DroneStorage => ("Инвентарь", format!("Вместимость МУЛа на ур. {next} — {} ед.", crate::drone::Drone::capacity(next))),
        R::DroneDrill => ("Бур", format!("На ур. {next} МУЛ дробит породу твёрдостью до {}.", vi_machines::progression::MINING_HARDNESS[(next - 1) as usize])),
    }
}

fn carried_research_material(game: &Game, id: MaterialId) -> u32 {
    [CarrySlot::Backpack, CarrySlot::Shovel].into_iter()
        .map(|slot| game.tools.carry_contents(slot).get(&id).copied().unwrap_or(0))
        .fold(0u32, u32::saturating_add)
}

fn research_objective(game: &Game, pinned: ResearchPin) -> Option<ResearchObjective> {
    research_objective_for(
        game.world_campaign(),
        &game.materials,
        pinned,
        game.research_menu_open,
        |id| carried_research_material(game, id),
    )
}

fn research_objective_for(
    campaign: &vi_machines::progression::CampaignProgress,
    materials: &MaterialRegistry,
    pinned: ResearchPin,
    at_table: bool,
    carried: impl FnOnce(MaterialId) -> u32,
) -> Option<ResearchObjective> {
    use ResearchProject as R;
    let (project, level, material, count, id) = [R::Drone, R::DroneSuction].into_iter()
        .chain(vi_machines::BUILDING_ORDER.into_iter().map(R::Building))
        .chain([R::DroneStorage, R::DroneDrill])
        .filter_map(|project| {
            let (material, count) = campaign.research_cost(project).ok()?;
            let id = materials.id(material);
            (count == 0 || id.is_some()).then_some((project, campaign.research_level(project), material, count, id))
        })
        .min_by_key(|&(project, level, _, _, _)| (pinned != Some((project, level)), level))?;
    let next = level + 1;
    let (label, effect) = research_project_info(project, next);
    let action = if level == 0 { "Изучить" } else { "Улучшить" };
    let title = format!("{action} «{label}» · ур. {next}");
    let (detail, resource, progress) = if count == 0 {
        let detail = if at_table { "Нажмите «Изучить» в карточке дрона" } else { "Откройте стол исследований [E]" };
        (detail, "Бесплатно".to_owned(), 1.0)
    } else {
        let sample_needed = !campaign.research.analyzed.iter().any(|known| known == material);
        let required = count + u32::from(sample_needed);
        let have = id.map_or(0, carried);
        let name = materials.display_name_for_key(material);
        let sample = if sample_needed { " · 1 ед. на анализ" } else { "" };
        let detail = if sample_needed && have > 0 {
            if at_table { "Нажмите «Анализ 1 ед.» в карточке проекта" } else { "Проанализируйте образец на столе исследований [E]" }
        } else if have < required {
            "Соберите материал на лопату или в рюкзак"
        } else if at_table && level > 0 {
            "Нажмите «Улучшить» в карточке проекта"
        } else if at_table {
            "Нажмите «Изучить» в карточке проекта"
        } else {
            "Откройте стол исследований [E]"
        };
        (detail, format!("{name} · {have}/{required} ед.{sample}"), (have as f32 / required as f32).min(1.0))
    };
    Some(ResearchObjective { title, detail: detail.into(), resource, progress, effect })
}

fn research_node(
    ui: &mut egui::Ui,
    game: &Game,
    materials: &MaterialRegistry,
    project: ResearchProject,
    pinned: &mut ResearchPin,
    actions: &mut HudActions,
) {
    use ResearchProject as R;
    let campaign = game.world_campaign();
    let level = campaign.research_level(project);
    let next = (level + 1).min(4);
    let max = if project == R::Drone { 1 } else { 4 };
    let (label, effect) = research_project_info(project, next);
    let research = if level == 0 { "Изучить" } else { "Улучшить" };
    let purchase = Some(InventoryAction::Research { project, expected_level: level });
    let (button, action, caption, detail, color) = match campaign.research_cost(project) {
        _ if level >= max => ("Готово", None, String::new(), "Максимальный уровень".to_owned(), MINT),
        Ok((_, 0)) => (research, purchase, "Бесплатно".to_owned(), "Материалы не расходуются.".to_owned(), MINT),
        Ok((name, count)) => {
            let id = materials.id(name);
            let resource = materials.display_name_for_key(name);
            let have = id.map_or(0, |id| carried_research_material(game, id));
            let caption = format!("{resource} {have}/{count}");
            if campaign.research.analyzed.iter().any(|item| item == name) {
                let ready = have >= count;
                let detail = format!("Стоимость — {count} ед. В рюкзаке и на лопате — {have} ед.");
                (research, purchase.filter(|_| ready), caption, detail, if ready { MINT } else { Color32::LIGHT_RED })
            } else {
                let action = id.filter(|_| have > 0).map(|material| InventoryAction::Analyze { material });
                let caption = format!("{caption} + образец");
                let detail = format!("Анализ расходует 1 ед. образца. Затем на исследование потребуется {count} ед.");
                ("Анализ 1 ед.", action, caption, detail, AMBER)
            }
        }
        Err(_) => {
            let requirement = match project {
                R::Building(kind) => vi_machines::BUILDING_ORDER.windows(2).find(|pair| pair[1] == kind)
                    .map_or("Предыдущая постройка", |pair| building_name(pair[0])),
                _ => "Дрон",
            };
            let caption = format!("Нужно · {requirement}");
            (research, None, caption, "Достаточно изучить первый уровень.".to_owned(), Color32::GRAY)
        }
    };
    ui.label(RichText::new(format!("Уровень {level} из {max}")).small().color(MINT));
    ui.label(RichText::new(label).size(23.0).strong());
    let (preview, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 128.0), egui::Sense::hover());
    ui.painter().rect_filled(preview, 8.0, Color32::from_rgb(17, 26, 34));
    research_preview(ui, preview.shrink(12.0), project);
    ui.label(effect);
    ui.separator();
    if !caption.is_empty() {
        ui.horizontal_wrapped(|ui| {
            if let Ok((material, count)) = campaign.research_cost(project) {
                if count > 0 {
                    if let Some(id) = materials.id(material) {
                        swatch(ui, materials.get(id).color);
                    }
                }
            }
            ui.colored_label(color, caption);
        });
    }
    ui.label(RichText::new(detail).small().weak());
    if ui.add_enabled(action.is_some(), egui::Button::new(button).min_size(egui::vec2(122.0, 30.0))).clicked() {
        actions.inventory_actions.extend(action);
    }
    if campaign.research_cost(project).is_ok() {
        let tracked = *pinned == Some((project, level));
        if ui.selectable_label(tracked, if tracked { "Снять цель" } else { "Отслеживать" }).clicked() {
            *pinned = (!tracked).then_some((project, level));
        }
    }
}

fn research_preview(ui: &mut egui::Ui, rect: egui::Rect, project: ResearchProject) {
    use ResearchProject as R;
    let tool = match project {
        R::Building(kind) => Tool::Build(kind),
        R::Drone => Tool::Empty,
        R::DroneSuction => Tool::Vacuum,
        R::DroneStorage => Tool::Build(MachineKind::Container),
        R::DroneDrill => Tool::HandDrill,
    };
    catalog_preview(ui, rect, tool);
}

fn research_graph(
    ui: &mut egui::Ui,
    game: &Game,
    drone: bool,
    selected: &mut ResearchProject,
    pinned: ResearchPin,
) {
    use ResearchProject as R;
    let side = ((ui.available_width() - 44.0) / 3.0).clamp(62.0, 146.0);
    let node_size = egui::vec2(side, 112.0);
    let spacing = egui::vec2(14.0, 24.0);
    let pitch = node_size + spacing;
    let (canvas, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), pitch.y * 3.0 + 8.0), egui::Sense::hover(),
    );
    let origin = egui::pos2(canvas.center().x - pitch.x, canvas.top() + node_size.y * 0.5 + 16.0);
    let mut nodes = Vec::new();
    if drone {
        for (project, column, row, parent) in [
            (R::Drone, 1, 0, None),
            (R::DroneSuction, 0, 1, Some(0)),
            (R::DroneStorage, 2, 1, Some(0)),
            (R::DroneDrill, 0, 2, Some(1)),
        ] {
            nodes.push((project, column, row, parent));
        }
    } else {
        for (i, kind) in vi_machines::BUILDING_ORDER.into_iter().enumerate() {
            let row = i / 3;
            let col = i % 3;
            let column = if row % 2 == 0 { col } else { 2 - col };
            nodes.push((R::Building(kind), column, row, i.checked_sub(1)));
        }
    }
    let rect_for = |column, row| egui::Rect::from_center_size(
        origin + egui::vec2(pitch.x * column as f32, pitch.y * row as f32), node_size,
    );
    ui.painter().rect_filled(canvas, 8.0, Color32::from_rgb(18, 27, 35));
    let campaign = game.world_campaign();
    for &(project, column, row, parent) in &nodes {
        if let Some(parent) = parent {
            let (_, source_column, source_row, _) = nodes[parent];
            let from = rect_for(source_column, source_row);
            let to = rect_for(column, row);
            let color = if campaign.research_available(project) { MINT } else { Color32::from_rgb(63, 84, 99) };
            let stroke = egui::Stroke::new(1.5, color);
            if source_row == row {
                ui.painter().line_segment([from.center(), to.center()], stroke);
            } else {
                let elbow_y = (from.bottom() + to.top()) * 0.5;
                ui.painter().add(egui::Shape::line(vec![from.center_bottom(), egui::pos2(from.center().x, elbow_y),
                    egui::pos2(to.center().x, elbow_y), to.center_top()], stroke));
            }
        }
    }
    for (index, &(project, column, row, _)) in nodes.iter().enumerate() {
        let rect = rect_for(column, row);
        let hit = ui.interact(rect, ui.id().with(("research_node", index)), egui::Sense::click());
        if hit.clicked() {
            *selected = project;
        }
        let level = campaign.research_level(project);
        let (label, _) = research_project_info(project, (level + 1).min(4));
        let available = campaign.research_available(project);
        let active = *selected == project;
        let fill = if active { Color32::from_rgb(28, 62, 65) } else { Color32::from_rgb(32, 45, 55) };
        let outline = if active { MINT } else if hit.hovered() { Color32::WHITE } else { Color32::from_rgb(64, 86, 100) };
        ui.painter().rect_filled(rect, 7.0, fill);
        ui.painter().rect_stroke(rect, 7.0, egui::Stroke::new(1.0, outline), egui::StrokeKind::Inside);
        research_preview(ui, egui::Rect::from_min_max(rect.min + egui::vec2(6.0, 6.0),
            egui::pos2(rect.right() - 6.0, rect.top() + 55.0)), project);
        let status = if pinned == Some((project, level)) { "Цель".to_owned() }
            else if !available { "Закрыто".to_owned() }
            else if level == 0 { "Доступно".to_owned() } else { format!("Ур. {level}") };
        let color = if available { Color32::WHITE } else { Color32::from_rgb(165, 181, 190) };
        let mut job = egui::text::LayoutJob::simple(label.to_owned(), egui::FontId::proportional(12.0), color, rect.width() - 8.0);
        job.halign = egui::Align::Center;
        job.wrap.max_rows = 2;
        let galley = ui.painter().layout_job(job);
        let text_pos = egui::pos2(rect.center().x, rect.top() + 57.0);
        ui.painter().with_clip_rect(rect).galley(text_pos, galley, color);
        ui.painter().text(rect.center_bottom() - egui::vec2(0.0, 8.0), Align2::CENTER_BOTTOM, status,
            egui::FontId::proportional(10.0), if available { MINT } else { color });
        hit.on_hover_text(label);
    }
}

fn research_tree(ui: &mut egui::Ui, game: &Game, materials: &MaterialRegistry, pinned: &mut ResearchPin, actions: &mut HudActions) {
    use ResearchProject as R;
    let id = ui.id().with("research_selection");
    let mut selected = ui.ctx().data_mut(|data| data.get_temp::<ResearchProject>(id))
        .or_else(|| pinned.map(|(project, _)| project))
        .unwrap_or(R::Building(vi_machines::BUILDING_ORDER[0]));
    let select_branch = |ui: &mut egui::Ui, selected: &mut ResearchProject| {
        let buildings = matches!(*selected, R::Building(_));
        if ui.selectable_label(buildings, "Постройки").clicked() && !buildings {
            *selected = R::Building(vi_machines::BUILDING_ORDER[0]);
        }
        if ui.selectable_label(!buildings, "Дрон МУЛ").clicked() && buildings {
            *selected = R::Drone;
        }
    };
    let width = ui.available_width();
    if width >= 725.0 {
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(egui::vec2(122.0, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                ui.set_width(122.0);
                select_branch(ui, &mut selected);
            });
            let details_width = (width * 0.28).clamp(220.0, 300.0);
            let graph_width = width - 122.0 - details_width - ui.spacing().item_spacing.x * 2.0;
            ui.allocate_ui_with_layout(egui::vec2(graph_width, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                ui.set_width(graph_width);
                research_graph(ui, game, !matches!(selected, R::Building(_)), &mut selected, *pinned);
            });
            ui.allocate_ui_with_layout(egui::vec2(details_width, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                ui.set_width(details_width);
                research_node(ui, game, materials, selected, pinned, actions);
            });
        });
    } else {
        ui.horizontal(|ui| select_branch(ui, &mut selected));
        research_graph(ui, game, !matches!(selected, R::Building(_)), &mut selected, *pinned);
        research_node(ui, game, materials, selected, pinned, actions);
    }
    ui.ctx().data_mut(|data| data.insert_temp(id, selected));
}

impl HudState {
    pub fn new() -> Self {
        Self {
            pinned: None,
            debug_view: "default",
            fps: 0.0,
            sound_captions: Default::default(),
            tps: 0.0,
            hardware: Default::default(),
            gpu_name: String::new(),
            gpu_api: String::new(),
            gpu_driver: String::new(),
            display_hz: None,
            upload_detail: Default::default(),
            ranges: Default::default(),
            upload_prep: Default::default(),
            rt_build: Default::default(),
            perf_page: Default::default(),
            cache: Default::default(),
            perf: Default::default(),
            show_details: false,
            message: None,
            rocket_flights: None,
            transfer_step: 100,
            transfer_slot: CarrySlot::Backpack,
            sort_player_by_count: false,
            sort_object_by_count: false,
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
            let text = format!("{} ×{}", mat.display_name, compact_number(n as f64));
            if selected == Some(m) {
                ui.label(RichText::new(format!("▶ {text}")).strong().color(Color32::from_rgb(255, 214, 64)));
            } else {
                ui.label(text);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("{} cr", compact_number(value))).weak());
            });
        });
    }
    total
}

/// Gravity, mass and spin of the moon; gets loud as the moon dies.
/// Rocket line of the cargo panel.
fn rocket_panel(ui: &mut egui::Ui, ship: &str, rocket: &RocketStatus, _materials: &MaterialRegistry) {
    let text = match rocket.phase {
        RocketPhase::Arrival => format!("{ship} · landing"),
        RocketPhase::PassengerLanded => format!("{ship} · landed"),
        RocketPhase::Loading => format!("{ship} · instant trading"),
        RocketPhase::Closing => format!("{ship} · closing bays"),
        RocketPhase::Countdown => format!("{ship} · lift-off in {} s", compact_number(rocket.seconds_left.ceil() as f64)),
        RocketPhase::Flight => format!("{ship} · back in {} s", compact_number(rocket.seconds_left.ceil() as f64)),
        RocketPhase::Opening => format!("{ship} · landed, opening bays"),
    };
    ui.label(RichText::new(text).strong());
}

/// Accent colour of a card by branch: collecting, breaking, backpack, explosives, buildings.
fn card_accent(reward: Reward) -> Color32 {
    match reward.branch() {
        0 => Color32::from_rgb(255, 170, 60),
        1 => Color32::from_rgb(235, 90, 80),
        2 => Color32::from_rgb(110, 210, 120),
        3 => Color32::from_rgb(250, 215, 70),
        5 => Color32::from_rgb(180, 130, 240),
        6 => Color32::from_rgb(70, 230, 100),
        7 => Color32::from_rgb(90, 225, 210),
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
        Reward::Pickaxe => {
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
        Reward::DrillVacuum => {
            p.rect_filled(rect(-0.85, -0.3, 0.15, 0.35), 5.0, steel);
            p.rect_filled(rect(-0.67, -0.12, -0.18, 0.07), 2.0, accent);
            p.add(egui::Shape::convex_polygon(vec![pt(0.13, -0.23), pt(0.9, 0.02), pt(0.13, 0.28)], accent, line(1.7)));
            p.rect_stroke(rect(0.25, -0.51, 0.67, 0.55), 2.5, line(3.0), egui::StrokeKind::Inside);
            p.line_segment([pt(0.07, -0.62), pt(0.77, -0.62)], line(2.0));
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
        Reward::LightCube => {
            p.rect_filled(rect(-0.65, -0.65, 0.65, 0.65), 3.0, Color32::from_rgb(45, 235, 75));
        }
        Reward::Building(kind) => match kind {

            vi_machines::MachineKind::Drill => {
                p.add(egui::Shape::convex_polygon(vec![pt(-0.65, 0.3), pt(0.65, 0.3), pt(0.0, -0.9)], Color32::TRANSPARENT, line(3.0)));
                p.line_segment([pt(-0.3, -0.2), pt(0.3, -0.2)], line(2.5));
                p.add(egui::Shape::convex_polygon(vec![pt(-0.3, 0.3), pt(0.3, 0.3), pt(0.0, 0.95)], steel, egui::Stroke::NONE));
            }
            _ => {
                p.circle_filled(pt(0.0, 0.0), s * 0.3, accent);
                p.circle_stroke(pt(0.0, 0.0), s * 0.6, line(3.0));
                p.circle_stroke(pt(0.0, 0.0), s * 0.9, egui::Stroke::new(2.0_f32, accent.gamma_multiply(0.5)));
            }
        },
    }
}

fn reward_name(reward: Reward) -> &'static str {
    match reward {
        Reward::Shovel => "Лопата",
        Reward::Pickaxe => "Молоток",
        Reward::Vacuum => "Пылесос",
        Reward::Drill => "Ручной бур",
        Reward::DrillVacuum => "Бур-пылесос",
        Reward::Backpack => "Рюкзак",
        Reward::Jetpack => "Ранец",
        Reward::Dynamite => "Динамит",
        Reward::LightCube => "Световой куб",
        Reward::Building(kind) => building_name(kind),
    }
}

fn reward_card(ui: &mut egui::Ui, info: &vi_machines::CardInfo, reward: Reward, width: f32) -> bool {
    let size = egui::vec2(width, 55.0);
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
    let p = ui.painter_at(rect);
    let accent = card_accent(reward);
    if response.hovered() || response.has_focus() {
        p.rect_filled(rect, 5.0, Color32::from_rgba_unmultiplied(25, 38, 51, 160));
        p.rect_stroke(rect, 5.0, egui::Stroke::new(1.5, accent), egui::StrokeKind::Inside);
    }
    paint_icon(&p, rect.left_center() + egui::vec2(25.0, 0.0), 15.0, reward, accent);
    let origin = rect.left_top() + egui::vec2(48.0, 9.0);
    let title = info.level.map_or_else(|| reward_name(reward).to_owned(), |level| {
        format!("{} · ур. {level}", reward_name(reward))
    });
    p.text(origin, Align2::LEFT_TOP, title, egui::FontId::proportional(14.0), Color32::WHITE);
    p.text(origin + egui::vec2(0.0, 20.0), Align2::LEFT_TOP, "Получить · 1 выбор", egui::FontId::proportional(13.0), accent);
    response.on_hover_text(format!("{}\nУлучшение применяется сразу. Кредиты не списываются.", compact_text(&info.description))).clicked()
}

fn transfer_step_selector(ui: &mut egui::Ui, step: &mut u32) {
    ui.horizontal(|ui| { ui.label("Transfer amount:"); for n in [1, 100, 1000] { ui.selectable_value(step, n, n.to_string()); } });
}

/// Name of a player store in the panels; the vacuum fills the backpack, so it shares the entry.
fn carry_slot_name(game: &Game, slot: CarrySlot) -> &'static str {
    match slot {
        CarrySlot::Backpack if game.tools.vacuum_unlocked() => "Backpack / Vacuum",
        CarrySlot::Backpack => "Backpack",
        CarrySlot::Shovel => "Shovel",
    }
}

/// Picks which of the player's stores the panel works with; hidden while only one is open.
fn carry_slot_selector(ui: &mut egui::Ui, game: &Game, slot: &mut CarrySlot) {
    if !game.tools.carry_slot_available(*slot) { *slot = CarrySlot::Backpack; }
    if !game.tools.carry_slot_available(CarrySlot::Shovel) { return; }
    ui.horizontal(|ui| {
        ui.label("Carry from / to:");
        for option in [CarrySlot::Backpack, CarrySlot::Shovel] {
            ui.selectable_value(slot, option, carry_slot_name(game, option));
        }
    });
}

fn sorted_inventory(items: &BTreeMap<MaterialId, u32>, materials: &MaterialRegistry, by_count: bool) -> Vec<(MaterialId, u32)> {
    let mut rows: Vec<_> = items.iter().map(|(&id, &count)| (id, count)).collect();
    rows.sort_by(|a, b| {
        let name = || materials.get(a.0).display_name.cmp(&materials.get(b.0).display_name);
        if by_count { b.1.cmp(&a.1).then_with(name) } else { name() }
    });
    rows
}

fn inventory_column_header(ui: &mut egui::Ui, title: &str, by_count: &mut bool) {
    ui.horizontal(|ui| { ui.strong(title); ui.label("Sort:"); ui.selectable_value(by_count, false, "Name"); ui.selectable_value(by_count, true, "Amount"); });
}

fn inventory_row(ui: &mut egui::Ui, material: &vi_core::Material, count: u32, capacity: u32, label: &str, arrow: &str, enabled: bool) -> Option<bool> {
    let color = Color32::from_rgb((material.color[0].clamp(0.0, 1.0) * 255.0) as u8, (material.color[1].clamp(0.0, 1.0) * 255.0) as u8, (material.color[2].clamp(0.0, 1.0) * 255.0) as u8);
    let mut transfer = None;
    ui.horizontal(|ui| {
        swatch(ui, material.color);
        ui.add(egui::ProgressBar::new(count as f32 / capacity.max(1) as f32).fill(color).desired_width(210.0).text(format!("{}{}  {}", material.display_name, label, count)));
        if ui.add_enabled(enabled, egui::Button::new(arrow)).clicked() { transfer = Some(ui.input(|i| i.modifiers.shift)); }
    });
    transfer
}

fn machine_accepts(kind: vi_machines::MachineKind, id: MaterialId, materials: &MaterialRegistry) -> bool {
    match kind {
        vi_machines::MachineKind::Compressor => materials.compressed(id).is_some(),
        vi_machines::MachineKind::Drill => materials.is_granular(id),
        MachineKind::Container | MachineKind::Collector => !materials.is_machine(id) && id != vi_core::AIR,
        _ => false,
    }
}

const AMBER: Color32 = Color32::from_rgb(255, 183, 75);
const MINT: Color32 = Color32::from_rgb(101, 225, 190);

fn hud_frame() -> egui::Frame {
    egui::Frame::new().fill(Color32::from_rgba_unmultiplied(11, 20, 28, 192))
        .corner_radius(5.0).inner_margin(egui::Margin::symmetric(9, 5))
}

fn panel_frame() -> egui::Frame {
    egui::Frame::new().fill(Color32::from_rgba_unmultiplied(16, 26, 36, 245))
        .corner_radius(7.0).inner_margin(14.0).stroke(egui::Stroke::new(1.0, Color32::from_gray(68)))
}

fn tool_reward(tool: Tool) -> Option<Reward> {
    Some(match tool {
        Tool::Shovel => Reward::Shovel,
        Tool::Pickaxe => Reward::Pickaxe,
        Tool::HandDrill => Reward::Drill,
        Tool::DrillVacuum => Reward::DrillVacuum,
        Tool::Vacuum => Reward::Vacuum,
        Tool::Dynamite => Reward::Dynamite,
        Tool::LightCube => Reward::LightCube,
        _ => return None,
    })
}

fn tool_hint(game: &Game) -> String {
    use crate::tools::RailTool;
    match game.tools.tool {
        Tool::Empty => "Цифры  Выбрать инструмент".into(),
        Tool::Shovel => "ЛКМ  Зачерпнуть    ПКМ  Высыпать".into(),
        Tool::Pickaxe => "ЛКМ  Разбить породу".into(),
        Tool::HandDrill => "ЛКМ  Бурить".into(),
        Tool::DrillVacuum => "ЛКМ  Бурить и собрать    ПКМ  Высыпать    Alt + колесо  Ресурс".into(),
        Tool::Vacuum => "ЛКМ  Собрать    ПКМ  Высыпать    Alt + колесо  Ресурс".into(),
        Tool::Dynamite => format!("ЛКМ  Бросить    Активно  {}", game.tools.dynamites.len()),
        Tool::LightCube => "ЛКМ  Бросить световой куб".into(),
        Tool::Build(MachineKind::Platform) => "ЛКМ  Построить    R  Ряд    Q/E  Поворот".into(),
        Tool::Build(MachineKind::TunnelDrill) => format!("ЛКМ  Вход в шахту    Q/E  Направление    Shift + колесо  Наклон {:.0}°    G  Сброс", game.tools.drill_degrees()),
        Tool::Build(_) => "ЛКМ  Построить    Q/E  Поворот    Alt  Шаг 5°    G  Сброс".into(),
        Tool::Rail(RailTool::Track) => {
            let mode = game.tools.rail_mode_label();
            format!("ЛКМ  Начало и конец    ПКМ  Отмена    R  Режим ({mode})")
        }
        Tool::Rail(RailTool::Corner) => "ЛКМ  Начало и конец поворота    ПКМ  Отмена".into(),
        Tool::Rail(RailTool::Support) => "ЛКМ  Поставить опору".into(),
        Tool::Rail(RailTool::Turnaround) => "ЛКМ  Разворот на свободном соединении".into(),
        Tool::Rail(RailTool::Cart) => "ЛКМ  Поставить вагонетку".into(),
    }
}

fn hand_toolbar(ui: &mut egui::Ui, game: &Game, actions: &mut HudActions) {
    use crate::tools::RailTool;
    let tools = game.tools.tool_bar();
    let width = (ui.ctx().content_rect().width() - 24.0).clamp(210.0, 488.0);
    let slot = (width / tools.len().max(1) as f32 - 4.0).clamp(24.0, 48.0);
    ui.set_width(width);
    ui.vertical_centered(|ui| {
        if let Some(progress) = game.removal_progress() {
            ui.add(egui::ProgressBar::new(progress).text("Демонтаж").fill(AMBER));
        } else if let Tool::Rail(kind) = game.tools.tool {
            if matches!(kind, RailTool::Track | RailTool::Corner) {
                if let Some(vi_machines::rail::RailEndpoint::Port { kind, .. }) = crate::rail_build::endpoint(
                    &game.world, &game.machines, game.target.as_ref(), game.player.eye(&game.world), game.player.view_dir(&game.world),
                ) {
                    let label = if kind == vi_machines::PortKind::Input { "Вход" } else { "Выход" };
                    hud_frame().show(ui, |ui| { ui.colored_label(MINT, label); });
                }
            }
            let needs_start = matches!(kind, RailTool::Track | RailTool::Corner) && game.tools.rail_start.is_none();
            if !needs_start {
                if let Err(blocked) = crate::rail_build::preview_blocked(&game.tools, &game.world, &game.machines,
                    game.target.as_ref(), game.player.eye(&game.world), game.player.view_dir(&game.world)) {
                    hud_frame().show(ui, |ui| { ui.colored_label(Color32::LIGHT_RED, crate::rail_build::blocked_label(&blocked)); });
                }
            }
        }
        hud_frame().show(ui, |ui| { ui.label(RichText::new(tool_hint(game)).size(13.0).color(Color32::WHITE)); });
        let total = slot * tools.len() as f32 + 4.0 * tools.len().saturating_sub(1) as f32;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.add_space(((width - total) * 0.5 - 4.0).max(0.0));
            for (index, tool) in tools.iter().copied().enumerate() {
                let Some(reward) = tool_reward(tool) else { continue };
                let (rect, response) = ui.allocate_exact_size(egui::vec2(slot, slot + 8.0), egui::Sense::click());
                let selected = game.tools.tool == tool;
                let accent = if selected { AMBER } else { Color32::from_rgb(156, 207, 220) };
                let p = ui.painter_at(rect);
                if selected || response.hovered() {
                    p.rect_filled(rect, 4.0, Color32::from_rgba_unmultiplied(11, 20, 28, 138));
                    p.rect_stroke(rect, 4.0, egui::Stroke::new(1.5, accent), egui::StrokeKind::Inside);
                }
                paint_icon(&p, rect.center(), slot * 0.32, reward, accent);
                p.text(rect.left_top() + egui::vec2(4.0, 1.0), Align2::LEFT_TOP, (index + 1).to_string(), egui::FontId::monospace(11.0), Color32::WHITE);
                let level = game.tools.tool_level(tool);
                for i in 0..4 {
                    let pip = egui::pos2(rect.left() + (i as f32 + 0.5) * slot / 4.0, rect.bottom() - 5.0);
                    p.rect_filled(egui::Rect::from_center_size(pip, egui::vec2(slot * 0.17, 2.5)), 1.0,
                        if i < level { accent } else { Color32::from_gray(65) });
                }
                let tooltip = if tool == Tool::DrillVacuum { "Бур-пылесос · Финальное улучшение".to_owned() }
                    else { format!("{} · {level}/4", reward_name(reward)) };
                if response.on_hover_text(tooltip).clicked() {
                    actions.select_tool = Some(if selected { Tool::Empty } else { tool });
                }
            }
        });
        hud_frame().show(ui, |ui| { ui.small("Tab  Постройки    F  Удерживать для демонтажа    B  Фонарь"); });
    });
}

fn building_name(kind: MachineKind) -> &'static str {
    match kind {
        MachineKind::Platform => "Фундамент",
        MachineKind::Drill => "Буровая",
        MachineKind::Container => "Контейнер",
        MachineKind::Compressor => "Компрессор",
        MachineKind::Rocket => "Грузовая ракета",
        MachineKind::CargoCapsule => "Грузовая капсула",
        _ => kind.display_name(),
    }
}

fn machine_description(kind: MachineKind) -> &'static str {
    match kind {
        MachineKind::Excavator | MachineKind::MiniExcavator => "Снимает грунт автоматически. [E] Управлять",
        MachineKind::TunnelDrill => "Прокладывает тоннель под управлением игрока. [E] Управлять",
        MachineKind::Crusher => "Автоматически проходит тоннель и оставляет освещение.",
        MachineKind::Collector => "Собирает ресурсы в воронку и передаёт их на рельсы.",
        MachineKind::Drill => "Добывает ресурсы под установкой.",
        MachineKind::Platform => "Выравнивает площадку для строительства.",
        MachineKind::Container => "Хранит ресурсы и передаёт их на рельсы.",
        MachineKind::Compressor => "Сжимает три единицы сыпучего материала в одну.",
        MachineKind::Rocket | MachineKind::CargoCapsule => "Принимает груз для продажи.",
    }
}

/// Orthographic model views shared by the construction and research catalogs.
fn catalog_preview(ui: &mut egui::Ui, rect: egui::Rect, tool: Tool) {
    use crate::tools::RailTool;
    use MachineKind::*;
    let tile = match tool {
        Tool::Build(Platform) => 0,
        Tool::Build(Container) => 1,
        Tool::Build(Drill) => 2,
        Tool::Build(Compressor) => 3,
        Tool::Build(Excavator | MiniExcavator) => 4,
        Tool::Build(TunnelDrill) => 5,
        Tool::Build(Crusher) => 6,
        Tool::Build(Collector) => 7,
        Tool::Rail(RailTool::Track) => 8,
        Tool::Rail(RailTool::Support) => 9,
        Tool::Rail(RailTool::Corner) => 10,
        Tool::Rail(RailTool::Cart) => 11,
        Tool::Empty => 12,
        Tool::Vacuum => 13,
        Tool::HandDrill | Tool::DrillVacuum => 14,
        Tool::Rail(RailTool::Turnaround) => 15,
        _ => return,
    };
    let id = egui::Id::new("catalog_models");
    let texture = ui.ctx().data(|data| data.get_temp::<egui::TextureHandle>(id)).unwrap_or_else(|| {
        let atlas = image::load_from_memory(include_bytes!("../../../assets/catalog.png")).expect("catalog atlas").into_rgba8();
        let pixels = egui::ColorImage::from_rgba_unmultiplied([atlas.width() as usize, atlas.height() as usize], &atlas);
        let texture = ui.ctx().load_texture("catalog", pixels, egui::TextureOptions::LINEAR);
        ui.ctx().data_mut(|data| data.insert_temp(id, texture.clone()));
        texture
    });
    let uv = egui::Rect::from_min_size(egui::pos2((tile % 4) as f32 * 0.25, (tile / 4) as f32 * 0.25), egui::Vec2::splat(0.25));
    let side = rect.width().min(rect.height());
    let scale = if tool == Tool::Build(MiniExcavator) { 0.76 } else { 1.0 };
    ui.painter().image(texture.id(), egui::Rect::from_center_size(rect.center(), egui::Vec2::splat(side * scale)), uv, Color32::WHITE);
}

/// One fixed inventory-style slot, showing the total line count rather than
/// just carts currently parked at this end. All changes remain tick actions.
fn depot_cart_slot(ui: &mut egui::Ui, status: vi_machines::rail::RailDepotStatus,
    endpoint: vi_machines::rail::RailEndpoint, removable: Option<u32>, actions: &mut HudActions) {
    use crate::tools::{InventoryAction, RailTool};
    let can_add = status.complete_line && status.line_count < status.line_capacity && status.reserved < status.capacity;
    ui.horizontal(|ui| {
        let (rect, response) = ui.allocate_exact_size(egui::vec2(88.0, 88.0), egui::Sense::click());
        ui.painter().rect_filled(rect, 5.0, Color32::from_rgb(17, 26, 34));
        ui.painter().rect_stroke(rect, 5.0, egui::Stroke::new(1.0, Color32::from_rgb(73, 92, 103)), egui::StrokeKind::Inside);
        if status.line_count > 0 {
            catalog_preview(ui, rect.shrink(12.0), Tool::Rail(RailTool::Cart));
        }
        ui.painter().text(rect.right_top() + egui::vec2(-7.0, 5.0), Align2::RIGHT_TOP,
            format!("/{}", status.line_capacity), egui::FontId::proportional(14.0), Color32::LIGHT_GRAY);
        ui.painter().text(rect.left_bottom() + egui::vec2(7.0, -5.0), Align2::LEFT_BOTTOM,
            status.line_count.to_string(), egui::FontId::proportional(18.0), Color32::WHITE);
        let add = InventoryAction::AddRailDepotCart { endpoint };
        let take = removable.map(|id| InventoryAction::TakeRailDepotCart { endpoint, id });
        if response.clicked_by(egui::PointerButton::Primary) {
            if let Some(action) = take { actions.inventory_actions.push(action); }
        }
        if can_add && response.clicked_by(egui::PointerButton::Secondary) { actions.inventory_actions.push(add); }
        response.on_hover_text("ЛКМ — забрать пустую вагонетку; ПКМ — положить вагонетку в это депо");
        ui.vertical(|ui| {
            ui.strong("Вагонетки на линии");
            ui.label(format!("{} / {}", status.line_count, status.line_capacity));
            if ui.add_enabled(can_add, egui::Button::new("+ Положить")).clicked() { actions.inventory_actions.push(add); }
            if ui.add_enabled(take.is_some(), egui::Button::new("− Забрать")).clicked() {
                if let Some(action) = take { actions.inventory_actions.push(action); }
            }
        });
    });
    if !status.complete_line { ui.weak("Соедините два конца линии."); }
    else if removable.is_none() && status.line_count > 0 { ui.weak("Забрать можно пустую вагонетку, ожидающую в этом депо."); }
}

fn catalog_name(tool: Tool) -> &'static str {
    match tool { Tool::Build(kind) => building_name(kind), _ => tool.label() }
}

fn catalog_status(game: &Game, tool: Tool) -> (String, bool) {
    match tool {
        Tool::Build(kind) if !game.world_campaign().unlocked(kind) => ("Закрыто".to_owned(), false),
        Tool::Build(kind) => game.machines.progression().building_price(kind)
            .map_or_else(|| ("Недоступно".to_owned(), false), |price| (format!("{} кр.", compact_number(price)), true)),
        _ => (String::new(), true),
    }
}

fn catalog_details(ui: &mut egui::Ui, game: &Game, tool: Tool, actions: &mut HudActions, preview_height: f32) {
    use crate::tools::RailTool;
    ui.label(RichText::new(catalog_name(tool)).size(23.0).strong());
    if preview_height > 0.0 {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), preview_height), egui::Sense::hover());
        ui.painter().rect_filled(rect, 7.0, Color32::from_rgb(11, 19, 27));
        catalog_preview(ui, rect.shrink(8.0), tool);
    }
    let (price, unlocked) = catalog_status(game, tool);
    let description = match tool {
        Tool::Build(kind) => machine_description(kind),
        Tool::Rail(RailTool::Track) => "Соединяет выход с входом. Участки до 20 м, повороты до 90°.",
        Tool::Rail(RailTool::Support) => "Фиксирует высоту пути и даёт две точки подключения.",
        Tool::Rail(RailTool::Corner) => "Поворачивает путь на 90° влево или вправо.",
        Tool::Rail(RailTool::Cart) => "Везёт груз по верху рельса и возвращается пустой снизу.",
        _ => "",
    };
    ui.add_space(6.0);
    ui.label(description);
    if let Tool::Build(kind) = tool {
        let bounds = kind.size_m(kind.default_length_m());
        ui.separator();
        ui.label(format!("Основание    {:.1} × {:.1} м", bounds.x, bounds.z));
        ui.label(format!("Высота          {:.1} м", bounds.y));
        if !unlocked { ui.colored_label(AMBER, "Откройте на столе исследований"); }
        else if game.machines.progression().building_price(kind).is_some_and(|cost| cost > game.machines.credits) {
            ui.colored_label(Color32::LIGHT_RED, "Не хватает кредитов");
        }
    }
    ui.add_space(8.0);
    let label = if price.is_empty() { "Выбрать".to_owned() } else { format!("Выбрать   ·   {price}") };
    let button = egui::Button::new(RichText::new(label).strong().color(Color32::BLACK)).fill(AMBER)
        .min_size(egui::vec2(ui.available_width(), 36.0));
    if ui.add_enabled(unlocked, button).clicked() { actions.select_tool = Some(tool); }
}

fn construction_menu(ctx: &egui::Context, game: &Game, actions: &mut HudActions) {
    let mut open = true;
    let size = ctx.content_rect().size();
    let width = (size.x - 64.0).clamp(260.0, 1120.0);
    let height = (size.y - 155.0).clamp(140.0, 620.0);
    let category = |tool| match tool {
        Tool::Rail(_) => 2,
        Tool::Build(MachineKind::Platform | MachineKind::Container | MachineKind::Compressor) => 1,
        _ => 0,
    };
    let id = egui::Id::new("construction_catalog");
    let mut selected = ctx.data(|d| d.get_temp::<Tool>(id)).unwrap_or_else(|| match game.tools.tool {
        tool @ (Tool::Rail(_) | Tool::Build(_)) => tool,
        _ => Tool::Build(MachineKind::Drill),
    });
    let tools: Vec<_> = vi_machines::BUILDING_ORDER.into_iter().map(Tool::Build)
        .chain(game.tools.build_tools().filter(|tool| matches!(tool, Tool::Rail(_)))).collect();
    egui::Window::new("Строительство").frame(panel_frame()).open(&mut open)
        .anchor(Align2::CENTER_CENTER, [0.0, 0.0]).resizable(false).collapsible(false)
        .show(ctx, |ui| {
            ui.set_width(width);
            ui.horizontal_wrapped(|ui| {
                for (index, label) in ["Добыча", "Постройки", "Рельсы"].into_iter().enumerate() {
                    let active = category(selected) == index;
                    let button = egui::Button::new(RichText::new(label).strong().color(if active { Color32::BLACK } else { Color32::WHITE }))
                        .fill(if active { AMBER } else { Color32::from_rgb(39, 54, 68) }).min_size(egui::vec2(80.0, 32.0));
                    if ui.add(button).clicked() && !active {
                        if let Some(&first) = tools.iter().find(|&&tool| category(tool) == index) { selected = first; }
                    }
                }
                ui.colored_label(MINT, format!("{} кр.", compact_number(game.machines.credits)));
            });
            ui.add_space(8.0);
            let wide = width >= 610.0;
            let grid_width = if wide { width * 0.65 } else { width };
            let columns = (grid_width / 145.0).floor().clamp(2.0, 3.0) as usize;
            let gap = 8.0;
            let card_width = (grid_width - gap * (columns - 1) as f32 - 12.0) / columns as f32;
            let tab = category(selected);
            let cards: Vec<_> = tools.iter().copied().filter(|&tool| category(tool) == tab).collect();
            let layout = if wide { egui::Layout::left_to_right(egui::Align::Min) } else { egui::Layout::top_down(egui::Align::Min) };
            ui.with_layout(layout, |ui| {
                let grid_height = if wide { height } else { height * 0.54 };
                let card_height = ((grid_height - gap) / 2.0).clamp(105.0, 205.0);
                ui.allocate_ui_with_layout(egui::vec2(grid_width, grid_height), egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.spacing_mut().item_spacing = egui::Vec2::splat(gap);
                    egui::ScrollArea::vertical().id_salt(("catalog", tab)).max_height(grid_height).show(ui, |ui| {
                        for row in cards.chunks(columns) {
                            ui.horizontal(|ui| {
                                for &tool in row {
                                    let (rect, hit) = ui.allocate_exact_size(egui::vec2(card_width, card_height), egui::Sense::click());
                                    let (price, available) = catalog_status(game, tool);
                                    if hit.clicked() {
                                        selected = tool;
                                        if available { actions.select_tool = Some(tool); }
                                    }
                                    let active = selected == tool;
                                    let p = ui.painter_at(rect);
                                    p.rect_filled(rect, 7.0, if hit.hovered() { Color32::from_rgb(41, 58, 72) } else { Color32::from_rgb(25, 38, 50) });
                                    if active { p.rect_stroke(rect, 7.0, egui::Stroke::new(1.5, AMBER), egui::StrokeKind::Inside); }
                                    p.text(rect.right_top() + egui::vec2(-10.0, 8.0), Align2::RIGHT_TOP, price, egui::FontId::proportional(12.0), if available { MINT } else { Color32::LIGHT_GRAY });
                                    let preview = egui::Rect::from_min_max(rect.min + egui::vec2(7.0, 22.0), rect.max - egui::vec2(7.0, 33.0));
                                    catalog_preview(ui, preview, tool);
                                    let font = (card_width / (catalog_name(tool).chars().count() as f32 * 0.61)).clamp(10.0, 15.0);
                                    p.text(rect.center_bottom() - egui::vec2(0.0, 16.0), Align2::CENTER_CENTER, catalog_name(tool), egui::FontId::proportional(font), if active { AMBER } else { Color32::WHITE });
                                }
                            });
                        }
                    });
                });
                let detail_height = if wide { height } else { height - grid_height - gap };
                let detail_width = if wide { width - grid_width - 12.0 } else { width };
                ui.allocate_ui_with_layout(egui::vec2(detail_width, detail_height), egui::Layout::top_down(egui::Align::Min), |ui| {
                    egui::ScrollArea::vertical().id_salt("build_detail").max_height(detail_height).show(ui, |ui| {
                        ui.set_width((detail_width - 14.0).max(100.0));
                        catalog_details(ui, game, selected, actions, if wide { (height * 0.43).min(230.0) } else { 0.0 });
                    });
                });
            });
        });
    ctx.data_mut(|d| d.insert_temp(id, selected));
    actions.close_build_menu = !open || actions.select_tool.is_some();
}

fn machine_menu(ui: &mut egui::Ui, game: &Game, inventory: &vi_machines::MachineInventory, materials: &MaterialRegistry, step: &mut u32, slot: &mut CarrySlot, player_sort: &mut bool, object_sort: &mut bool, actions: &mut HudActions) {
    ui.heading(inventory.kind.display_name());
    ui.label(machine_description(inventory.kind));
    if inventory.read_only { ui.label("Transport cargo in motion (view only)"); }
    transfer_step_selector(ui, step);
    carry_slot_selector(ui, game, slot);
    let slot = *slot;
    ui.label("Shift + click an arrow to transfer all of that resource.");
    ui.columns(2, |columns| {
        let ui = &mut columns[0];
        inventory_column_header(ui, carry_slot_name(game, slot), player_sort);
        for (id, amount) in sorted_inventory(game.tools.carry_contents(slot), materials, *player_sort) {
            let enabled = !inventory.read_only && machine_accepts(inventory.kind, id, materials);
            if let Some(all) = inventory_row(ui, materials.get(id), amount, game.tools.carry_capacity(slot), "", ">", enabled) {
                actions.inventory_actions.push(crate::tools::InventoryAction::Machine { id: inventory.id, material: id, count: if all { u32::MAX } else { *step }, to_machine: true, slot });
            }
        }
        let ui = &mut columns[1];
        inventory_column_header(ui, "Machine", object_sort);
        let mut items = inventory.input.clone();
        for (&id, &n) in &inventory.output { *items.entry(id).or_default() += n; }
        for (id, amount) in sorted_inventory(&items, materials, *object_sort) {
            let label = if inventory.kind == vi_machines::MachineKind::Compressor { if inventory.input.contains_key(&id) { " (in)" } else { " (out)" } } else { "" };
            if let Some(all) = inventory_row(ui, materials.get(id), amount, inventory.capacity, label, "<", !inventory.read_only) {
                actions.inventory_actions.push(crate::tools::InventoryAction::Machine { id: inventory.id, material: id, count: if all { u32::MAX } else { *step }, to_machine: false, slot });
            }
        }
    });
    ui.separator();
    ui.horizontal(|ui| {
        if ui.add_enabled(!inventory.read_only, egui::Button::new("Put all ->").min_size(egui::vec2(210.0, 32.0))).clicked() {
            for (&material, &n) in game.tools.carry_contents(slot) { if n > 0 && machine_accepts(inventory.kind, material, materials) { actions.inventory_actions.push(crate::tools::InventoryAction::Machine { id: inventory.id, material, count: u32::MAX, to_machine: true, slot }); } }
        }
        if ui.add_enabled(!inventory.read_only, egui::Button::new("<- Take all").min_size(egui::vec2(210.0, 32.0))).clicked() {
            let ids: std::collections::BTreeSet<_> = inventory.input.keys().chain(inventory.output.keys()).copied().collect();
            for material in ids { actions.inventory_actions.push(crate::tools::InventoryAction::Machine { id: inventory.id, material, count: u32::MAX, to_machine: false, slot }); }
        }
    });
    if ui.button("Close [E]").clicked() { actions.close_rocket_menu = true; }
}

#[derive(Debug, PartialEq)]
enum CreditObjective {
    Sell { target: f64, remaining: f64, progress: f32 },
    Choose { pending: u32 },
    NoOffers,
}

fn credit_objective(
    credit: &CreditProgress,
    balance: f64,
    has_offers: bool,
    equipment_maxed: bool,
) -> CreditObjective {
    if credit.pending > 0 {
        return if has_offers {
            CreditObjective::Choose { pending: credit.pending }
        } else {
            CreditObjective::NoOffers
        };
    }

    let target = credit.next_milestone;
    if equipment_maxed || !target.is_finite() || target <= 0.0 {
        return CreditObjective::NoOffers;
    }
    CreditObjective::Sell {
        target,
        remaining: (target - balance).max(0.0),
        progress: (balance / target).clamp(0.0, 1.0) as f32,
    }
}

fn objective_credits(value: f64) -> String {
    if value > 0.0 && value < 0.01 {
        return "менее 0,01".into();
    }
    if value.abs() >= 1_000_000.0 || !value.is_finite() {
        return compact_number(value);
    }
    let text = format!("{value:.2}");
    text.trim_end_matches('0').trim_end_matches('.').replace('.', ",")
}

// A narrow outline keeps the world visible even against bright terrain.
fn goal_line(ui: &mut egui::Ui, text: &str, size: f32, color: Color32) {
    let galley = ui.painter().layout(text.to_owned(), egui::FontId::proportional(size), color, ui.available_width());
    let (rect, _) = ui.allocate_exact_size(galley.size(), egui::Sense::hover());
    let painter = ui.painter();
    for (x, y) in [(-1., 0.), (1., 0.), (0., -1.), (0., 1.), (1., 2.)] {
        painter.galley_with_override_text_color(rect.min + egui::vec2(x, y), galley.clone(), Color32::from_black_alpha(185));
    }
    painter.galley(rect.min, galley, color);
}

fn goal_bar(ui: &mut egui::Ui, progress: f32, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 3.), egui::Sense::hover());
    ui.painter().rect_filled(rect.expand(1.), 2., Color32::from_black_alpha(155));
    ui.painter().rect_filled(rect, 1., Color32::from_white_alpha(65));
    if progress > 0. {
        let fill = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width() * progress.min(1.), rect.height()));
        ui.painter().rect_filled(fill, 1., color);
    }
}

fn player_objective(ui: &mut egui::Ui, game: &Game, rocket: Option<&RocketStatus>, pinned: ResearchPin) {
    production::draw(ui, game, pinned);
    ui.add_space(12.);
    let campaign = game.world_campaign();
    let equipment_maxed = [
        campaign.pickaxe, campaign.shovel, campaign.vacuum, campaign.backpack,
        campaign.drill, campaign.dynamite, campaign.jetpack, campaign.light_cube,
    ].into_iter().all(|level| level >= 4);
    let balance = game.machines.credits;
    let has_offers = rocket.is_some_and(|status| !status.offers.is_empty());
    match credit_objective(&campaign.credit_progress, balance, has_offers, equipment_maxed) {
        CreditObjective::Sell { target, remaining, progress } => {
            goal_line(ui, "СНАРЯЖЕНИЕ", 12., AMBER);
            goal_line(ui, &format!("Накопите {} кр. для улучшения", objective_credits(target)), 16., Color32::WHITE);
            goal_bar(ui, progress, AMBER);
            goal_line(ui, &format!("Продайте ресурсов ещё на {} кр.", objective_credits(remaining)), 14., Color32::WHITE);
        }
        CreditObjective::Choose { pending } => {
            goal_line(ui, &format!("Выберите улучшение  ×{pending}"), 17., AMBER);
            let ship = if game.machines.cargo_capsule_placement().is_some() { "капсуле" } else { "ракете" };
            goal_line(ui, &format!("Подойдите к {ship} и нажмите [E]"), 14., Color32::WHITE);
        }
        CreditObjective::NoOffers => {}
    }

}

fn cargo_ship_name(game: &Game) -> &'static str {
    if game.machines.cargo_capsule_placement().is_some() {
        building_name(MachineKind::CargoCapsule)
    } else {
        building_name(MachineKind::Rocket)
    }
}

fn rocket_menu(ui: &mut egui::Ui, game: &Game, rocket: &RocketStatus, materials: &MaterialRegistry, step: &mut u32, slot: &mut CarrySlot, player_sort: &mut bool, actions: &mut HudActions) {
    let campaign = game.world_campaign();
    ui.heading(cargo_ship_name(game));
    ui.colored_label(AMBER, format!("{} кр.", compact_number(game.machines.credits)));
    let credit = &campaign.credit_progress;
    let progress = (credit.record / credit.next_milestone.max(1.0)).clamp(0.0, 1.0) as f32;
    ui.separator();
    ui.strong("Улучшения");
    ui.label(format!("Рекорд {} / {} кр.  ·  Доступно {}", compact_number(credit.record), compact_number(credit.next_milestone), credit.pending));
    ui.add(egui::ProgressBar::new(progress).fill(AMBER).desired_height(5.0))
        .on_hover_text("Каждый новый порог кредитов даёт один выбор улучшения.");
    if credit.pending > 0 && !rocket.offers.is_empty() {
        let width = ui.available_width().min(224.0);
        ui.horizontal_wrapped(|ui| {
            for (index, &reward) in rocket.offers.iter().enumerate() {
                let info = campaign.card_info(reward, &[], game.machines.progression());
                if reward_card(ui, &info, reward, width) {
                    actions.reward_toggles.push(index);
                }
            }
        });
    }
    ui.collapsing("Снаряжение и постройки", |ui| {
        let equipment = [
            (Reward::Pickaxe, campaign.pickaxe), (Reward::Shovel, campaign.shovel),
            (Reward::Drill, campaign.drill), (Reward::Vacuum, campaign.vacuum),
            (Reward::Backpack, campaign.backpack), (Reward::Jetpack, campaign.jetpack),
            (Reward::Dynamite, campaign.dynamite), (Reward::LightCube, campaign.light_cube),
        ];
        ui.horizontal_wrapped(|ui| {
            for (reward, level) in equipment.into_iter().chain(vi_machines::BUILDING_ORDER.into_iter()
                .map(|kind| (Reward::Building(kind), campaign.building_level(kind)))) {
                ui.label(format!("{} {level}/4", reward_name(reward)));
            }
            let combo = if campaign.drill_vacuum { "Разблокирован" }
                else if campaign.drill_vacuum_available() { "Доступен в следующем выборе" }
                else { "Требуются бур IV и пылесос IV" };
            ui.label(format!("Бур-пылесос: {combo}"));
        });
    });
    if !campaign.parcels.is_empty() {
        ui.collapsing(format!("Ожидают доставки · {}", campaign.parcels.len()), |ui| {
            for parcel in &campaign.parcels { ui.label(parcel.label()); }
        });
    }
    ui.separator();
    ui.strong("Продажа ресурсов");
    transfer_step_selector(ui, step);
    carry_slot_selector(ui, game, slot);
    let slot = *slot;
    let items = game.tools.carry_contents(slot);
    if items.is_empty() {
        ui.weak("Нет ресурсов для продажи.");
    } else {
        inventory_column_header(ui, carry_slot_name(game, slot), player_sort);
        let cell = game.target.filter(|_| rocket.phase == RocketPhase::Loading).map(|hit| hit.cell);
        for (id, held) in sorted_inventory(items, materials, *player_sort) {
            let material = materials.get(id);
            ui.horizontal_wrapped(|ui| {
                swatch(ui, material.color);
                ui.label(format!("{} ×{}", material.display_name, compact_number(held as f64)));
                ui.weak(format!("{} кр./ед.", compact_number(material.price as f64)));
                let sold = ui.add_enabled(cell.is_some(), egui::Button::new(format!("Продать {}", held.min(*step))))
                    .on_hover_text("Shift + клик — продать весь запас этого ресурса.")
                    .clicked();
                if let Some(cell) = cell.filter(|_| sold) {
                    let count = if ui.input(|input| input.modifiers.shift) { u32::MAX } else { *step };
                    actions.inventory_actions.push(InventoryAction::Rocket { cell, material: id, count, slot });
                }
            });
        }
        let sold = ui.add_enabled(cell.is_some(), egui::Button::new("Продать все ресурсы")).clicked();
        if let Some(cell) = cell.filter(|_| sold) {
            for &material in items.keys() {
                actions.inventory_actions.push(InventoryAction::Rocket { cell, material, count: u32::MAX, slot });
            }
        }
    }
    ui.separator();
    if ui.button("Закрыть [E]").clicked() {
        actions.close_rocket_menu = true;
    }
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
fn tool_fill_gauge(ctx: &egui::Context, game: &Game, actions: &mut HudActions) {
    let tool_fill = match game.tools.tool {
        Tool::Shovel => (
            game.tools.shovel_total() as f32 / game.tools.shovel_capacity().max(1) as f32,
            game.tools.shovel_total(),
        ).into(),
        Tool::Vacuum | Tool::DrillVacuum => Some((game.tools.backpack_fill(), game.tools.backpack_total())),
        _ => None,
    };
    if tool_fill.is_none() && game.tools.backpack_level() == 0 && game.tools.backpack.is_empty() {
        return;
    }
    egui::Area::new(egui::Id::new("tool_fill"))
        .anchor(Align2::LEFT_BOTTOM, [14.0, -14.0])
        .show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    if let Some((fill, count)) = tool_fill {
                        ui.allocate_ui_with_layout(egui::vec2(44.0, 0.0), egui::Layout::top_down(egui::Align::Center), |ui| {
                            let (rect, _) = ui.allocate_exact_size(egui::vec2(26.0, 140.0), egui::Sense::hover());
                            let p = ui.painter_at(rect);
                            p.rect_filled(rect, 4.0, Color32::from_rgb(20, 24, 32));
                            let fill = egui::Rect::from_min_max(
                                egui::pos2(rect.left(), rect.bottom() - rect.height() * fill.clamp(0.0, 1.0)),
                                rect.max,
                            );
                            p.rect_filled(fill, 4.0, Color32::from_rgb(100, 190, 225));
                            p.rect_stroke(rect, 4.0, egui::Stroke::new(1.5_f32, Color32::from_gray(120)), egui::StrokeKind::Inside);
                            ui.label(RichText::new(compact_number(count as f64)).size(13.0).color(Color32::WHITE));
                        });
                    }
                    if game.tools.backpack_level() > 0 || !game.tools.backpack.is_empty() {
                        ui.vertical(|ui| {
                            ui.set_min_width(190.0);
                            ui.label(RichText::new("Alt + колесо: выбрать ресурс").color(Color32::LIGHT_GRAY));
                            if game.tools.backpack.is_empty() {
                                ui.label("Рюкзак пуст");
                            }
                            for (&id, &amount) in &game.tools.backpack {
                                let material = game.materials.get(id);
                                let color: Color32 = egui::Rgba::from_rgb(material.color[0], material.color[1], material.color[2]).into();
                                let selected = game.tools.selected_material() == Some(id);
                                let text = format!("{}{} · {}", if selected { "▶ " } else { "" }, material.display_name, compact_number(amount as f64));
                                let (rect, response) = ui.allocate_exact_size(egui::vec2(190.0, 27.0), egui::Sense::click());
                                let painter = ui.painter_at(rect);
                                painter.rect_filled(rect, 3.0, Color32::from_rgb(12, 16, 22));
                                let track = egui::Rect::from_min_max(egui::pos2(rect.left(), rect.bottom() - 5.0), rect.max);
                                painter.rect_filled(track, 2.0, Color32::from_gray(45));
                                let fill = (amount as f32 / game.tools.backpack_capacity().max(1) as f32).clamp(0.0, 1.0);
                                painter.rect_filled(egui::Rect::from_min_size(track.min, egui::vec2(track.width() * fill, track.height())), 2.0, color);
                                painter.text(rect.left_top() + egui::vec2(5.0, 2.0), Align2::LEFT_TOP, text,
                                    egui::FontId::proportional(13.0), if selected { Color32::from_rgb(255, 220, 110) } else { Color32::WHITE });
                                if response.on_hover_text("Выбрать ресурс · также можно использовать Alt + колесо").clicked() {
                                    actions.select_resource = Some(id);
                                }
                            }
                        });
                    }
                });
            });
        });
}

/// Screen point (points) of a world point and its distance along the view, metres; `None`
/// behind the camera.
pub(crate) fn project(ctx: &egui::Context, camera: &vi_render::Camera, p: glam::Vec3) -> Option<(egui::Pos2, f32)> {
    let screen = ctx.content_rect();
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

fn tutorial_caption_job(text: &str, elapsed: f32, width: f32) -> egui::text::LayoutJob {
    let boundary = crate::tutorial::typed_boundary(text, elapsed);
    let mut job = egui::text::LayoutJob::default();
    let format = egui::TextFormat { font_id: egui::FontId::proportional(18.0), color: Color32::WHITE, ..Default::default() };
    job.append(&text[..boundary], 0.0, format.clone());
    // Reserve the complete caption's layout: letters appear without the popup
    // jumping or changing its wrapping as the text grows.
    job.append(&text[boundary..], 0.0, egui::TextFormat { color: Color32::TRANSPARENT, ..format });
    job.wrap.max_width = width;
    job.halign = egui::Align::Center;
    job
}

fn tutorial_overlay(ctx: &egui::Context, game: &Game) {
    let intro = game.tutorial_intro_elapsed();
    let step = if intro.is_some() { Step::Descent } else { game.tutorial.step };
    if step == Step::Complete { return; }
    let screen = ctx.content_rect();
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("tutorial_marks")));
    let accent = Color32::from_rgb(255, 205, 55);
    if step == Step::Deliver {
        draw_receiver_zones(ctx, game, &painter, accent);
    }
    let outline = |rect: egui::Rect| painter.rect_stroke(rect, 6.0, egui::Stroke::new(3.0, accent), egui::StrokeKind::Outside);
    if step == Step::FindResource {
        outline(egui::Rect::from_min_size(egui::pos2(screen.right() - 285.0, screen.top() + 6.0), egui::vec2(275.0, 125.0)));
    }
    if step == Step::Inspector {
        outline(egui::Rect::from_center_size(egui::pos2(screen.center().x, screen.top() + 52.0), egui::vec2(260.0, 95.0)));
    }
    if step == Step::Shovel {
        outline(egui::Rect::from_center_size(egui::pos2(screen.center().x, screen.bottom() - 44.0), egui::vec2(400.0, 70.0)));
    }
    let target = match step {
        Step::Deliver => game.machines.rocket_receivers().into_iter().min_by(|a, b|
            a.distance_squared(game.player.feet).total_cmp(&b.distance_squared(game.player.feet))),
        Step::Rocket => game.machines.rocket_placement().map(|(origin, rotation)| origin + rotation * glam::Vec3::Y * 1.7 * vi_core::units::VOXELS_PER_METRE),
        _ => None,
    };
    if let Some(target) = target {
        let (point, _) = rocket_bearing(screen, &game.view_camera(), target);
        painter.circle_stroke(point, 20.0, egui::Stroke::new(3.0, accent));
        painter.line_segment([point + egui::vec2(0.0, -46.0), point + egui::vec2(0.0, -25.0)], egui::Stroke::new(3.0, accent));
        painter.add(egui::Shape::convex_polygon(vec![point + egui::vec2(-7.0, -29.0), point + egui::vec2(7.0, -29.0), point + egui::vec2(0.0, -20.0)], accent, egui::Stroke::NONE));
    }
    let (text, elapsed) = match intro {
        Some(elapsed) => crate::tutorial::introduction(elapsed),
        None => (crate::tutorial::instruction(step, game.machines.cargo_capsule_placement().is_some()), game.tutorial.elapsed),
    };
    if text.is_empty() { return; }
    let width = (screen.width() - 70.0).clamp(0.0, 680.0);
    egui::Area::new("tutorial_instruction".into()).order(egui::Order::Tooltip)
        .anchor(Align2::CENTER_BOTTOM, [0.0, -145.0]).show(ctx, |ui| {
            egui::Frame::popup(ui.style()).fill(Color32::from_black_alpha(225)).stroke(egui::Stroke::new(2.0, accent))
                .inner_margin(12.0).show(ui, |ui| {
                    ui.set_width(width);
                    ui.label(tutorial_caption_job(text, elapsed, width));
                });
        });
}

fn draw_receiver_zones(ctx: &egui::Context, game: &Game, painter: &egui::Painter, color: Color32) {
    let camera = game.view_camera();
    let stroke = egui::Stroke::new(2.0, color);
    for zone in game.machines.rocket_receiver_zones() {
        for (a, b) in [(0,1), (0,2), (1,3), (2,3), (4,5), (4,6), (5,7), (6,7), (0,4), (1,5), (2,6), (3,7)] {
            if let (Some((a, _)), Some((b, _))) = (project(ctx, &camera, zone[a]), project(ctx, &camera, zone[b]) ) {
                painter.line_segment([a, b], stroke);
            }
        }
    }
}

/// Navigation stays anchored to the launch pad, including while the rocket is away.
fn rocket_beacon(ctx: &egui::Context, game: &Game) {
    let Some((origin, rotation)) = game.machines.rocket_placement() else { return };
    let camera = game.view_camera();
    let voxel_m = vi_core::units::WORLD_VOXEL_SIZE_M;
    let distance_m = origin.distance(camera.position) * voxel_m;
    if distance_m < 20.0 { return; }
    let capsule = game.machines.cargo_capsule_placement().is_some();
    let height = if capsule { 2.8 } else { vi_machines::ROCKET_HEIGHT_M };
    let target = origin + rotation * glam::Vec3::Y * (height / voxel_m);
    if distance_m < HOLOGRAM_RANGE_M {
        let to = target - camera.position;
        let hidden = vi_world::raycast(&game.world, camera.position, to.normalize(), to.length())
            .is_some_and(|hit| hit.distance < to.length() - 4.0);
        if !hidden { return; }
    }
    let (center, edge) = rocket_bearing(ctx.content_rect(), &camera, target);
    let color = Color32::from_rgb(HOLO.0, HOLO.1, HOLO.2);
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Background, egui::Id::new("rocket_beacon")));
    painter.circle_filled(center, 17.0, Color32::from_black_alpha(190));
    painter.circle_stroke(center, 17.0, egui::Stroke::new(2.0, color));
    let outline: &[(f32, f32)] = if capsule {
        &[(-4.0, -10.0), (4.0, -10.0), (8.0, 7.0), (-8.0, 7.0)]
    } else {
        &[(0.0, -11.0), (5.0, -3.0), (5.0, 7.0), (-5.0, 7.0), (-5.0, -3.0)]
    };
    painter.add(egui::Shape::convex_polygon(outline.iter().map(|&(x, y)| center + egui::vec2(x, y)).collect(), color, egui::Stroke::NONE));
    painter.line_segment([center + egui::vec2(0.0, 8.0), center + egui::vec2(0.0, 12.0)], egui::Stroke::new(2.0, color));
    if edge {
        let dir = (center - ctx.content_rect().center()).normalized();
        let side = egui::vec2(-dir.y, dir.x);
        let tip = center + dir * 26.0;
        painter.line_segment([tip - dir * 6.0 + side * 5.0, tip], egui::Stroke::new(2.0, color));
        painter.line_segment([tip - dir * 6.0 - side * 5.0, tip], egui::Stroke::new(2.0, color));
    }
    painter.text(center + egui::vec2(0.0, 23.0), Align2::CENTER_TOP,
        format!("{} · {} m", cargo_ship_name(game).to_ascii_uppercase(), compact_number(distance_m as f64)), egui::FontId::proportional(13.0), Color32::WHITE);
}

fn rocket_hologram_position(origin: glam::Vec3, rotation: glam::Quat, eye: glam::Vec3, height_m: f32, orbit_m: f32) -> Option<glam::Vec3> {
    let voxel_m = vi_core::units::WORLD_VOXEL_SIZE_M;
    if origin.distance(eye) * voxel_m > HOLOGRAM_RANGE_M { return None; }
    let up = rotation * glam::Vec3::Y;
    let offset = eye - origin;
    let horizontal = offset - up * offset.dot(up);
    let radial = horizontal.try_normalize().unwrap_or(rotation * glam::Vec3::Z);
    Some(origin + up * (height_m / voxel_m) + radial * (orbit_m / voxel_m))
}

#[cfg(test)]
mod rocket_hologram_tests {
    use super::*;

    #[test]
    fn follows_the_nearest_side_at_fixed_platform_eye_height() {
        let rotation = glam::Quat::from_rotation_z(0.4);
        let origin = glam::Vec3::new(100.0, 40.0, 25.0);
        for angle in [0.0_f32, 0.7, 1.8, 3.5, 5.2] {
            let radial = glam::Vec3::new(angle.sin(), 0.0, angle.cos());
            for eye_y in [8.0, 17.4, 50.0] {
                let eye = origin + rotation * (radial * 40.0 + glam::Vec3::Y * eye_y);
                let position = rocket_hologram_position(origin, rotation, eye, 1.74, HOLOGRAM_ORBIT_M).unwrap();
                let local = rotation.inverse() * (position - origin);
                let expected = radial * (HOLOGRAM_ORBIT_M / vi_core::units::WORLD_VOXEL_SIZE_M) + glam::Vec3::Y * 17.4;
                assert!((local - expected).length() < 1e-4);
            }
        }
        assert!(rocket_hologram_position(origin, rotation, origin + rotation * glam::Vec3::X * 201.0, 1.74, HOLOGRAM_ORBIT_M).is_none());
        assert!(rocket_hologram_position(origin, rotation, origin + rotation * glam::Vec3::X * 199.0, 1.74, HOLOGRAM_ORBIT_M).is_some());
        assert!(rocket_hologram_position(origin, rotation, origin, 1.74, HOLOGRAM_ORBIT_M).unwrap().is_finite());
    }
}

/// Billboard on the nearest side of the rocket at standing eye height above the pad.
/// It always faces the camera. It fades out when the
/// bays shut and is hidden behind terrain.
fn rocket_hologram(ctx: &egui::Context, game: &Game, rocket: &RocketStatus) {
    if rocket.hologram <= 0.01 || game.tutorial.step == crate::tutorial::Step::Descent {
        return;
    }
    let camera = game.view_camera();
    let Some((origin, rotation)) = game.machines.rocket_placement() else { return };
    let capsule = game.machines.cargo_capsule_placement().is_some();
    if capsule && origin.distance(camera.position) * vi_core::units::WORLD_VOXEL_SIZE_M < CAPSULE_HOLOGRAM_NEAR_M {
        return;
    }
    let (height, orbit, width_m) = if capsule {
        (CAPSULE_HOLOGRAM_HEIGHT_M, 0.0, CAPSULE_HOLOGRAM_WIDTH_M)
    } else {
        (game.player.config.eye_height, HOLOGRAM_ORBIT_M, HOLOGRAM_WIDTH_M)
    };
    let Some(position) = rocket_hologram_position(origin, rotation, camera.position, height, orbit) else { return };
    let Some((center, distance_m)) = project(ctx, &camera, position) else { return };
    let to = position - camera.position;
    if let Some(hit) = vi_world::raycast(&game.world, camera.position, to.normalize(), to.length()) {
        if hit.distance < to.length() - 4.0 {
            return;
        }
    }
    let screen = ctx.content_rect();
    let points_per_m = screen.height() / (2.0 * (camera.fov_y * 0.5).tan() * distance_m);
    let width = (width_m * points_per_m).clamp(HOLOGRAM_MIN_PT, HOLOGRAM_MAX_PT);
    let k = width / 260.0;
    let rect = egui::Rect::from_center_size(center, egui::vec2(width, 100.0 * k));
    let a = rocket.hologram;
    let holo = |alpha: f32| Color32::from_rgba_unmultiplied(HOLO.0, HOLO.1, HOLO.2, (alpha * a * 255.0) as u8);
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Background, egui::Id::new("rocket_hologram")));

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
    let progress = &game.machines.campaign().credit_progress;
    text(egui::pos2(center.x, rect.top() + 18.0 * k), "INSTANT TRADING".into(), 13.0, 0.8);
    text(egui::pos2(center.x, rect.top() + 46.0 * k), format!("{} cr", compact_number(game.machines.credits)), 20.0, 1.0);
    text(egui::pos2(center.x, rect.top() + 76.0 * k), format!("Next upgrade: {} cr", compact_number(progress.next_milestone)), 12.0, 0.85);
}

fn moon_lines(ui: &mut egui::Ui, moon: &MoonReport) {
    let weak = moon.gravity_fraction < 0.5;
    let gravity = format!(
        "Gravity: {} m/s² ({}% of surface gravity)",
        compact_number(moon.gravity as f64),
        compact_number((moon.gravity_fraction * 100.0) as f64)
    );
    ui.label(if weak {
        RichText::new(gravity).color(Color32::from_rgb(255, 190, 90))
    } else {
        RichText::new(gravity)
    });
    ui.label(format!(
        "Moon mass remaining: {}%",
        compact_number((moon.mass_fraction * 100.0) as f64)
    ));
    ui.label(format!(
        "Mass shipped off-world: {} t",
        compact_number(moon.shipped_tonnes as f64)
    ));
    let lock = if (moon.spin_ratio - 1.0).abs() < 1e-3 {
        "locked to Earth".to_string()
    } else {
        format!("{}× orbital rate", compact_number(moon.spin_ratio as f64))
    };
    ui.label(format!(
        "Spin period: {} days per turn ({lock})",
        compact_number(moon.spin_period_days as f64)
    ));
    ui.label(format!("Gravity tilt: {}°", compact_number(moon.tilt_deg as f64)));
    ui.label(format!("Grains in flight: {}", compact_number(moon.grains as f64)));
}

fn frametime_graph(ui: &mut egui::Ui, history_ms: &VecDeque<crate::profiling::FrameSample>) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 60.0), egui::Sense::hover());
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
        egui::FontId::monospace(12.0),
        Color32::LIGHT_GREEN,
    );
    painter.text(
        rect.left_top() + egui::vec2(4.0, 2.0),
        Align2::LEFT_TOP,
        format!("{FRAMETIME_GRAPH_MS:.0} ms"),
        egui::FontId::monospace(12.0),
        PERF_DIM,
    );
    let curves: [(&str, Color32, fn(&crate::profiling::FrameSample) -> Option<f32>); 3] = [
        ("Frame", Color32::from_rgb(110, 195, 255), |s| Some(s.frame_ms)),
        ("CPU Frame", Color32::from_rgb(255, 194, 100), |s| s.cpu_ms),
        ("GPU Frame", Color32::from_rgb(130, 225, 160), |s| s.gpu_ms),
    ];
    for (_, color, value) in &curves {
        let mut points = Vec::new();
        for (index, sample) in history_ms.iter().enumerate() {
            if let Some(ms) = value(sample).filter(|ms| ms.is_finite()) {
                let x = rect.left() + index as f32 / history_ms.len().saturating_sub(1).max(1) as f32 * rect.width();
                let y = rect.bottom() - (ms / FRAMETIME_GRAPH_MS).clamp(0.0, 1.0) * rect.height();
                points.push(egui::pos2(x, y));
            } else if !points.is_empty() {
                painter.add(egui::Shape::line(std::mem::take(&mut points), egui::Stroke::new(1.5, *color)));
            }
        }
        if !points.is_empty() {
            painter.add(egui::Shape::line(points, egui::Stroke::new(1.5, *color)));
        }
    }
    ui.horizontal(|ui| {
        for (name, color, value) in &curves {
            let latest = history_ms.back().and_then(value);
            ui.label(RichText::new(format!("{name}: {}", latest.map_or("N/A".to_owned(), ms_label)))
                .size(14.0).color(*color).monospace());
        }
    }).response.on_hover_text("Frame: interval between frames, including waits.\nCPU Frame: main-thread work after image acquisition and before submission; excludes presentation and the simulation worker.\nGPU Frame: latest available whole-frame GPU timestamp measurement; results arrive asynchronously.");
}

const PERF_WINDOW_WIDTH: f32 = 600.0;
/// Reference layout height; scale is a function of viewport only.
const PERF_WINDOW_HEIGHT: f32 = 860.0;
/// Horizontal gap between the F3 panel and the viewport edge, in egui points.
const PERF_MARGIN: f32 = 10.0;
/// Body text of the F3 window; lists use it so they stay readable at a glance.
const PERF_TEXT: f32 = 15.0;
pub(crate) const PERF_DIM: Color32 = Color32::from_gray(160);

/// Milliseconds with one decimal below 100 ms, none above.
pub(crate) fn ms_label(value: f32) -> String {
    if value >= 100.0 { format!("{value:.0} ms") } else { format!("{value:.1} ms") }
}

fn perf_card(ui:&mut egui::Ui,width:f32,name:&str,value:String,unit:&str) {
    let (rect,response)=ui.allocate_exact_size(egui::vec2(width,60.0),egui::Sense::hover());
    let painter=ui.painter().with_clip_rect(rect);
    painter.rect_filled(rect,7.0,Color32::from_white_alpha(14));
    painter.text(rect.center_top()+egui::vec2(0.0,5.0),Align2::CENTER_TOP,name,egui::FontId::proportional(13.0),PERF_DIM);
    let size=(width/(value.chars().count().max(1) as f32)*1.5).clamp(13.0,23.0);
    painter.text(rect.center()+egui::vec2(0.0,1.0),Align2::CENTER_CENTER,value,egui::FontId::monospace(size),Color32::WHITE);
    painter.text(rect.center_bottom()-egui::vec2(0.0,4.0),Align2::CENTER_BOTTOM,unit,egui::FontId::proportional(12.0),PERF_DIM);
    let hint=match name {"CPU"=>"Game process usage across all logical CPUs", "GPU"=>"Busiest GPU engine used by the game process", "VRAM"=>"Dedicated GPU memory attributed to this process", "RAM"=>"Game process resident RAM", "TPS"=>"Actual measured simulation ticks per second", _=>"Actual measured frames per second"};
    response.on_hover_text(hint);
}

/// Value and unit for a byte count: MiB below 1 GiB, GiB above.
fn memory_value(bytes: Option<u64>) -> (String, &'static str) {
    match bytes {
        Some(b) if b >= 1 << 30 => (format!("{:.1}", b as f64 / (1u64 << 30) as f64), "GiB"),
        Some(b) => (format!("{:.0}", b as f64 / 1_048_576.0), "MiB"),
        None => ("—".to_owned(), ""),
    }
}

fn memory_text(bytes: Option<u64>) -> String {
    let (value, unit) = memory_value(bytes);
    if unit.is_empty() { value } else { format!("{value} {unit}") }
}

fn percent_text(value: Option<f32>) -> String {
    value.map_or("—".to_owned(), |v| format!("{v:.0}"))
}

/// One "name  value" line of a system list; call inside an `egui::Grid`.
fn info_row(ui: &mut egui::Ui, name: &str, value: String) {
    ui.label(RichText::new(name).size(PERF_TEXT).color(PERF_DIM));
    ui.label(RichText::new(value).size(PERF_TEXT));
    ui.end_row();
}

/// System and scene lists shown in the F4 details window.
fn system_details(ui: &mut egui::Ui, hud: &HudState, game: &Game) {
    let perf = &hud.perf;
    let hardware = &hud.hardware;
    ui.label(RichText::new("System").heading().strong());
    egui::Grid::new("system_info").num_columns(2).spacing([18.0, 4.0]).min_col_width(130.0).show(ui, |ui| {
        let pending = |text: &str| if text.is_empty() { "…".to_owned() } else { text.to_owned() };
        info_row(ui, "CPU", hardware.cpu_name.clone());
        info_row(ui, "Threads", format!("{} · system load {}%", hardware.logical_cpus, percent_text(hardware.cpu_system)));
        info_row(ui, "GPU", pending(&hud.gpu_name));
        info_row(ui, "Graphics API", pending(&hud.gpu_api));
        info_row(ui, "Driver", pending(&hud.gpu_driver));
        info_row(ui, "GPU memory", format!(
            "{} dedicated · {} shared", memory_text(hardware.gpu_memory_bytes), memory_text(hardware.gpu_shared_memory_bytes)));
        let graphics = &game.graphics;
        info_row(ui, "Render", format!(
            "{:.0}% scale · {} · {} shadows",
            graphics.scale_in_use * 100.0,
            if graphics.progressive == 1 { "Standard" } else { "Cached" },
            crate::graphics::shadow_name(graphics.shadows),
        ));
        // The software limit only exists without VSync; with it the display sets the pace.
        info_row(ui, "Presentation", match (graphics.vsync, graphics.fps_limit) {
            (true, _) => format!("VSync on · display {}", hud.display_hz.map_or("refresh rate".to_owned(), |hz| format!("{hz:.0} Hz"))),
            (false, 0) => "VSync off · uncapped".to_owned(),
            (false, limit) => format!("VSync off · limit {limit} FPS"),
        });
        info_row(ui, "Build", format!(
            "v{} · {} · {}", env!("CARGO_PKG_VERSION"), env!("VI_GIT_COMMIT"),
            if cfg!(debug_assertions) { "debug" } else { "release" }));
    });
    if perf.valid {
        ui.add_space(8.0);
        ui.label(RichText::new("Scene").heading().strong());
        let r = &perf.render;
        egui::Grid::new("scene_info").num_columns(2).spacing([18.0, 4.0]).min_col_width(130.0).show(ui, |ui| {
            info_row(ui, "Draw calls", r.draw_calls.to_string());
            info_row(ui, "glTF models", format!("{} drawn · {} culled · {} calls", r.models_drawn, r.models_culled, r.model_draw_calls));
            info_row(ui, "Flying voxels", compact_number(r.flying_voxels as f64));
            info_row(ui, "Smoke puffs", compact_number(r.smoke_puffs as f64));
            info_row(ui, "GPU upload", format!("{:.1} KiB/frame", perf.upload_bytes / 1024.0));
            info_row(ui, "Simulation worker", format!(
                "tick {} · idle {} · {} ticks", ms_label(perf.sim.tick_ms), ms_label(perf.sim.wait_ms), perf.sim_ticks));
        });
    }
}

/// A label that occupies a single stable row; never wraps into the layout.
fn perf_line(ui:&mut egui::Ui,text:&str,color:Color32,size:f32) {
    let (r,_)=ui.allocate_exact_size(egui::vec2(ui.available_width(),size+4.0),egui::Sense::hover());
    ui.painter().with_clip_rect(r).text(r.left_center(),Align2::LEFT_CENTER,text,egui::FontId::proportional(size),color);
}

fn budget_group(ui:&mut egui::Ui,title:&str,total:Option<f32>,reference:f32,reference_label:&str,color:Color32,rows:&[crate::perf_view::Timing]) {
    ui.add_space(5.0);
    let total_label=total.map_or("—".to_owned(),|ms|format!("{} ({:.0}%)",ms_label(ms),100.0*ms/reference));
    let heading=format!("{title}  |  {total_label}  /  {reference_label}");
    let tone=if total.is_some_and(|t|t>reference){Color32::from_rgb(255,155,105)}else{color};
    perf_line(ui,&heading,tone,16.0);
    for (name,value) in rows { crate::perf_view::draw_timing(ui,name,*value,reference,color,0); }
}

fn perf_overview(ui:&mut egui::Ui,hud:&HudState,history:&VecDeque<crate::profiling::FrameSample>,presentation:Option<(bool,u32)>) {
    use crate::perf_view as v;
    let p=&hud.perf;
    let cpu_color=Color32::from_rgb(255,194,100);
    let gpu_color=Color32::from_rgb(130,225,160);
    let sim_color=Color32::from_rgb(110,195,255);
    perf_line(ui,"Frame interval • includes waiting and presentation",Color32::WHITE,15.0);
    frametime_graph(ui,history);
    let percentile_line=|name:&str,t:&crate::profiling::Percentiles| {
        let label=|ms|if p.valid{ms_label(ms)}else{"—".to_owned()};
        format!("{name}  median {}   p95 {}   p99 {}   worst {}",label(t.p50),label(t.p95),label(t.p99),label(t.max))
    };
    perf_line(ui,&percentile_line("Frame",&p.frame_ms),PERF_DIM,13.0);
    perf_line(ui,&percentile_line("CPU path",&p.critical_path_ms),PERF_DIM,13.0);
    perf_line(ui,"p95 / p99: 95% / 99% of frames at or below these times.",PERF_DIM,12.0);
    let pacing = match presentation {
        Some((true,_))=>format!("VSync on • display {}",hud.display_hz.map_or("refresh unknown".to_owned(),|v|format!("{v:.0} Hz"))),
        Some((false,0))=>"VSync off • no FPS limit".to_owned(),
        Some((false,limit))=>format!("VSync off • limit {limit} FPS"),
        None=>"Presentation settings unavailable".to_owned(),
    };
    perf_line(ui,&pacing,PERF_DIM,12.0);
    perf_line(ui,"CPU and GPU overlap; tick time is separate. Do not sum the totals.",PERF_DIM,12.0);
    let gpu=p.gpu.latest.as_ref();
    let gpu_title=match gpu {
        Some(t) if t.frame>0.0 && t.frame.is_finite()=>"GPU · last frame",
        Some(_)=>"GPU · pass sum only",
        None if p.gpu.supported=>"GPU · waiting for timestamps",
        None=>"GPU · no timestamps",
    };
    budget_group(ui,gpu_title,gpu.map(|t|t.budget_ms()),v::FRAME_BUDGET_MS,"16.7 ms (60 FPS ref.)",gpu_color,&v::gpu_summary(gpu));
    budget_group(ui,"CPU · main thread / frame (mean)",p.valid.then(||p.cpu.critical_path_ms()),v::FRAME_BUDGET_MS,"16.7 ms (60 FPS ref.)",cpu_color,&v::cpu_frame_summary(p));
    let sim_valid=p.valid&&p.sim_ticks>0;
    budget_group(ui,"CPU · simulation worker / tick (mean)",sim_valid.then_some(p.sim.tick_ms),v::TICK_BUDGET_MS,"33.3 ms (30 TPS)",sim_color,&v::sim_summary(p));
    let idle=if sim_valid{ms_label(p.sim.wait_ms)}else{"—".to_owned()};
    perf_line(ui,&format!("Worker idle between requests: {idle}  •  {} ticks in sample; idle is not work",p.sim_ticks),PERF_DIM,12.0);
}

fn perf_details(ui:&mut egui::Ui,hud:&HudState) {
    use crate::perf_view::{self as v,PerfPage};
    let p=&hud.perf;
    let color=Color32::from_rgb(130,225,160);
    match hud.perf_page {
        PerfPage::GpuPasses=>{
            perf_line(ui,"GPU pass timings • latest completed timestamp sample",Color32::WHITE,16.0);
            perf_line(ui,"Bars use 16.7 ms as the 60 FPS reference; passes do not include presentation.",PERF_DIM,13.0);
            if let Some(t)=p.gpu.latest.as_ref(){
                let whole=if t.frame>0.0 {ms_label(t.frame)}else{"not measured".to_owned()};
                perf_line(ui,&format!("Pass sum: {}   |   Whole GPU frame: {whole}",ms_label(t.total())),color,15.0);
                v::detail_tree(ui,&v::gpu_timing_tree(t),v::FRAME_BUDGET_MS,color,0);
                perf_line(ui,"Other GPU frame time (when known) is outside the named passes.",PERF_DIM,13.0);
            }else{perf_line(ui,if p.gpu.supported{"Waiting for timestamps"}else{"GPU timestamp queries are unavailable"},PERF_DIM,14.0);}
        },
        PerfPage::UploadBreakdown=>{
            perf_line(ui,"CPU upload preparation • LAST sync, not the frame average",Color32::WHITE,16.0);
            perf_line(ui,"Indented timings are included in their parent. Do not sum parent + children.",PERF_DIM,13.0);
            perf_line(ui,"Bars use 16.7 ms reference. This page is for finding streaming/upload costs.",PERF_DIM,13.0);
            if p.valid { v::detail_tree(ui,&v::cpu_upload_tree(hud),v::FRAME_BUDGET_MS,Color32::from_rgb(255,194,100),0); }
            else {perf_line(ui,"Waiting for CPU samples",PERF_DIM,14.0);}
        },
        PerfPage::UploadCounters=>{
            perf_line(ui,"Upload & streaming counters • last sync",Color32::WHITE,16.0);
            perf_line(ui,"Counts are work items / regions / bytes, not frame milliseconds.",PERF_DIM,13.0);
            if p.valid {
                let mut notes=Vec::new();
                v::detail_notes(&v::cpu_upload_tree(hud),&mut notes);
                for note in notes { ui.label(RichText::new(note).size(14.0).color(PERF_DIM)); ui.add_space(5.0); }
            } else {perf_line(ui,"Waiting for CPU samples",PERF_DIM,14.0);}
        },
        PerfPage::Overview=>{}
    }
}

/// Fixed bounds and reference typography. Only viewport dimensions affect the
/// transform. A measured value, long counter, or no-data transition must never
/// change the panel's position, width, height or text scale.
fn perf_window(ctx:&egui::Context,hud:&mut HudState,frametimes_ms:&VecDeque<crate::profiling::FrameSample>,presentation:Option<(bool,u32)>) {
    let screen=ctx.content_rect();
    if !screen.is_positive(){return;}
    let margin=PERF_MARGIN.min(screen.width()*0.1);
    let scale=((screen.width()-2.0*margin)/PERF_WINDOW_WIDTH).min(screen.height()/PERF_WINDOW_HEIGHT).min(1.0).max(0.01);
    let area_id=egui::Id::new("performance [F3]");
    let layer=egui::LayerId::new(egui::Order::Middle,area_id);
    let transform=egui::emath::TSTransform::from_scaling(scale);
    ctx.set_transform_layer(layer,transform);
    let local_screen=transform.inverse()*screen;
    let panel_size=egui::vec2(PERF_WINDOW_WIDTH,local_screen.height());
    egui::Area::new(area_id).order(egui::Order::Middle).constrain(false)
        .constrain_to(local_screen).fixed_pos(local_screen.left_top()+egui::vec2(margin/scale,0.0)).default_size(panel_size)
        .show(ctx,|ui| {
            // egui provides the untransformed screen clip by default. In this
            // layer we must use inverse-transformed coordinates or the bottom
            // gets clipped twice at 720p.
            ui.set_clip_rect(local_screen);
            // Allocate one exact rectangle. A separate clipped child never measures
            // or expands the outer area, even if a diagnostic line is very long.
            let (panel,_)=ui.allocate_exact_size(panel_size,egui::Sense::hover());
            ui.painter().rect_filled(panel,12.0,Color32::from_rgba_unmultiplied(16,17,20,230));
            let inner=panel.shrink(14.0);
            let mut child=ui.new_child(egui::UiBuilder::new().max_rect(inner).layout(egui::Layout::top_down(egui::Align::Min)));
            let ui=&mut child;
            ui.set_width(inner.width());
            ui.set_clip_rect(inner.intersect(local_screen));
            ui.visuals_mut().override_text_color=Some(Color32::WHITE);
            ui.spacing_mut().item_spacing=egui::vec2(6.0,2.0);
            // The scene diagnostic view is independent of the timing page.
            // Paint both header fields in the existing fixed row so cycling
            // Alt+F3 cannot change the panel or push any timing rows down.
            let (header, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 23.0), egui::Sense::hover());
            let painter = ui.painter().with_clip_rect(header);
            painter.text(header.left_center(), Align2::LEFT_CENTER, "Voxel Industry · Performance", egui::FontId::proportional(19.0), Color32::WHITE);
            let render_view = if cfg!(any(debug_assertions, test)) { format!("View: {}  |  Alt+F3", hud.debug_view) } else { format!("View: {}", hud.debug_view) };
            painter.text(header.right_center(), Align2::RIGHT_CENTER, render_view, egui::FontId::proportional(13.0), Color32::from_rgb(255,194,100));
            perf_line(ui,&format!("{}  |  Shift+F4: next timing page   F4: system   F3: close",hud.perf_page.title()),PERF_DIM,12.0);
            let hardware=&hud.hardware;
            let cpu=hardware.cpu_game.map_or_else(||"—".to_owned(),|v|format!("{v:.1}"));
            let (vram,vram_unit)=memory_value(hardware.gpu_memory_bytes);
            let (ram,ram_unit)=memory_value(hardware.process_memory_bytes);
            let cards=[("FPS",format!("{:.0}",hud.fps),""),("TPS",format!("{:.0}",hud.tps),""),
                ("CPU",cpu,"%"),("GPU",percent_text(hardware.gpu_game),"%"),("VRAM",vram,vram_unit),("RAM",ram,ram_unit)];
            let gap=ui.spacing().item_spacing.x;
            let card_w=(inner.width()-5.0*gap)/6.0;
            ui.horizontal(|ui|for (name,value,unit) in cards {perf_card(ui,card_w,name,value,unit);});
            ui.add_space(4.0);
            if hud.perf_page==crate::perf_view::PerfPage::Overview {perf_overview(ui,hud,frametimes_ms,presentation);}
            else {perf_details(ui,hud);}
        });
}

fn camera_debug(ui: &mut egui::Ui, game: &Game) {
    let camera = game.camera();
    let frame = crate::scene::SurfaceFrame::at(camera.up);
    let forward = camera.forward.normalize_or_zero();
    let yaw = forward.dot(frame.east).atan2(forward.dot(frame.north))
        .to_degrees().rem_euclid(360.0);
    let pitch = forward.dot(frame.up).clamp(-1.0, 1.0).asin().to_degrees();
    ui.label(RichText::new("Camera").strong().heading());
    ui.label("Position (world voxels)");
    ui.monospace(format!(
        "X: {}\nY: {}\nZ: {}",
        compact_number(camera.position.x as f64), compact_number(camera.position.y as f64), compact_number(camera.position.z as f64),
    ));
    ui.monospace(format!("Yaw: {}°\nPitch: {}°", compact_number(yaw as f64), compact_number(pitch as f64)))
        .on_hover_text("Angles in the local tangent frame. Positive pitch looks up; positive yaw turns east.");
    ui.monospace(format!("FOV: {}°", compact_number(camera.fov_y.to_degrees() as f64)));
    ui.label("F6: copy camera pose and render settings");
    if ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::F6)) {
        // Debug formatting preserves the f32 values needed to reproduce roundoff bugs.
        ui.ctx().copy_text(format!(
            "Camera position: world voxels\nYaw (local): {yaw:.9} deg\nPitch (local): {pitch:.9} deg\n{camera:#?}\nRender scale: {}\nProgressive block: {}\nShadows: {}\nRay cost view: {}",
            game.graphics.scale_in_use,
            game.graphics.progressive,
            crate::graphics::shadow_name(game.graphics.shadows),
            game.graphics.ray_cost,
        ));
    }
}

/// Show the persisted, pause-aware debug play clock on the ordinary HUD as
/// well as the pause menu. Seconds make its running state immediately visible.
#[cfg(debug_assertions)]
fn debug_playtime_label(elapsed: std::time::Duration) -> String {
    let seconds = elapsed.as_secs();
    format!("{:02}:{:02}:{:02}", seconds / 3600, seconds / 60 % 60, seconds % 60)
}

#[cfg(debug_assertions)]
fn draw_debug_playtime(ctx: &egui::Context, elapsed: std::time::Duration) {
    // The top strip beside the version label is clear of the goal panel,
    // target inspector, tutorial skip control and bottom tool bar.
    egui::Area::new("live_playtime".into())
        .anchor(Align2::RIGHT_TOP, [-76.0, 4.0])
        .order(egui::Order::Foreground)
        .interactable(false)
        .show(ctx, |ui| {
            egui::Frame::new().fill(Color32::from_black_alpha(160))
                .corner_radius(4.0).inner_margin(egui::Margin::symmetric(7, 3))
                .show(ui, |ui| {
                    ui.label(RichText::new(debug_playtime_label(elapsed)).monospace().size(14.0).color(Color32::WHITE));
                });
        });
}

/// Ordinary in-game HUD.
pub fn draw(
    ctx: &egui::Context,
    game: &Game,
    hud: &mut HudState,
    upload: UploadStats,
    grabbed: bool,
    generating: Option<&str>,
    show_debug: bool,
    frametimes_ms: &VecDeque<crate::profiling::FrameSample>,
) -> HudActions {
    #[cfg(debug_assertions)]
    let receiver_debug = show_debug || std::env::var_os("VI_SHOW_RECEIVER_ZONES").is_some();
    #[cfg(not(debug_assertions))]
    let receiver_debug = show_debug;
    if receiver_debug {
        let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("receiver_zones")));
        draw_receiver_zones(ctx, game, &painter, Color32::from_rgb(255, 205, 55));
    }
    if !game.paused && generating.is_none() {
        hud.sound_captions.draw(ctx, game);
    }
    #[cfg(any(debug_assertions, test))]
    if let Some(scene) = &game.cataclysm {
        egui::Area::new("cataclysm_controls".into())
            .anchor(Align2::LEFT_TOP, [18.0, 18.0])
            .show(ctx, |ui| {
                egui::Frame::window(ui.style()).fill(Color32::from_black_alpha(175)).show(ui, |ui| {
                    ui.label(RichText::new("Раскол планеты").strong().size(22.0));
                    if scene.elapsed < crate::cataclysm::IMPACT_S {
                        ui.label(format!("До столкновения: {:.1} с", crate::cataclysm::IMPACT_S - scene.elapsed));
                    } else {
                        ui.label("Планета раскололась — фрагменты разлетаются");
                        ui.label(format!("Песок выброшен с поверхности, ядро из {} остаётся целым", game.materials.display_name_for_key("cheese")));
                        ui.label(format!("Физическое время после удара: {:.2} с · замедленное воспроизведение", scene.physical_age()));
                    }
                    ui.label("Мышь / WASD — вращать камеру");
                    ui.label("Колесо / Space / Ctrl — приближение");
                    ui.label("P — пауза   R — повторить   Esc — курсор / настройки");
                    if !grabbed { ui.label("Щёлкните по сцене для управления камерой"); }
                    if game.paused { ui.label(RichText::new("Пауза").color(Color32::YELLOW)); }
                });
            });
        return HudActions::default();
    }
    let mut actions = HudActions::default();
    let materials = game.materials.clone();
    #[cfg(debug_assertions)]
    if generating.is_none() {
        draw_debug_playtime(ctx, game.playtime.elapsed(std::time::Instant::now()));
    }

    // Release: F3 is a static overlay (FPS, camera, rendering, player, planet); the deep
    // profiling window and its F4 toggle exist only in debug builds.
    let deep_profiling = cfg!(debug_assertions);
    if show_debug && deep_profiling {
        perf_window(ctx, hud, frametimes_ms, Some((game.graphics.vsync,game.graphics.fps_limit)));
    }
    if show_debug && (hud.show_details || !deep_profiling) {
        // Reserve two stable columns and scale typography to fit the viewport.
        let available = ctx.content_rect().size() - egui::vec2(32.0, 32.0);
        let scale = (available.x / 1120.0).min(available.y / 820.0).min(1.0).max(0.1);
        egui::Window::new("debug [F3]")
            .title_bar(false)
            .resizable(false)
            .anchor(Align2::RIGHT_TOP, [-10.0, 22.0])
            .fixed_size(egui::vec2(1120.0 * scale, 800.0 * scale))
            .scroll(false)
            .frame(egui::Frame::window(&ctx.global_style()).fill(Color32::from_black_alpha(150)))
            .show(ctx, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                ui.visuals_mut().override_text_color = Some(Color32::WHITE);
                for font in ui.style_mut().text_styles.values_mut() {
                    font.size *= scale;
                }
                ui.spacing_mut().item_spacing *= scale;
                ui.columns(2, |columns| {
                    let (left, right) = columns.split_at_mut(1);
                    let ui = &mut left[0];
                    if !deep_profiling {
                        ui.label(RichText::new(format!("FPS: {:.0}", hud.fps)).strong().heading());
                        ui.separator();
                    }
                    camera_debug(ui, game);
                    ui.separator();
                    if deep_profiling {
                        system_details(ui, hud, game);
                    }
                    let ui = &mut right[0];
                    ui.label(RichText::new("Rendering").strong().heading());
                    ui.label(format!("VSync: {}", if game.graphics.vsync { "on" } else { "off" }));
                    if !game.graphics.vsync {
                        ui.label(if game.graphics.fps_limit == 0 {
                            "Frame limit: off".to_string()
                        } else {
                            format!("Frame limit: {} FPS", compact_number(game.graphics.fps_limit as f64))
                    });
                }
                ui.label(format!("Render scale: {:.0}%", game.graphics.scale_in_use * 100.0));
                {
                    let m = |voxels: f32| voxels * vi_core::units::WORLD_VOXEL_SIZE_M;
                    let r = hud.ranges;
                    ui.label(format!(
                        "Ranges (m): exact {:.0}; near LOD {:.0}; far LOD {:.0}; objects {:.0}",
                        m(r.exact), m(r.near_lod), m(r.far_lod), m(r.object_draw)
                    ));
                    ui.label(format!(
                        "Shadows {:.0}; streaming {:.0}; simulation {:.0}",
                        m(r.shadow), m(r.streaming), game.world.rules().simulation_radius_m as f32
                    ));
                }
                ui.label(format!("Shadows: {}", crate::graphics::shadow_name(game.graphics.shadows)));
                ui.label(format!("Render mode: {}",if game.graphics.progressive==1 {"Standard"} else {"Cached Progressive"}));
                ui.label(format!("GI: {}",if game.graphics.gi {"On"} else {"Off"}));
                {
                    let c=hud.cache;
                    ui.label(format!("Primary rays: {} / {}; reused {}; max age {} frames",compact_number(c.primary_rays as f64),compact_number(c.pixels as f64),compact_number(c.reused as f64),compact_number(c.max_age as f64)));
                    ui.label(format!("Geometry + caches: {} ms / 8 ms; GI: {} ms / 2 ms",compact_number(c.geometry_ms as f64),compact_number(c.gi_ms as f64)));
                    ui.label(format!("Clipmap updated texels: {}; GI rays: {}; GI age {} frames",compact_number(c.clipmap_texels as f64),compact_number(c.gi_rays as f64),compact_number(c.gi_age as f64)));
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
                    compact_number(upload.bricks_in_use as f64), compact_number(upload.brick_capacity as f64)
                ));
                ui.label(format!("Chunk uploads this frame: {}", compact_number(upload.chunks as f64)));
                ui.label(format!("Region uploads this frame: {}", compact_number(upload.bricks as f64)));
                ui.separator();
                ui.label(RichText::new("Player and moon").strong().heading());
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
                    ui.label(format!("Depth below surface: {} m", compact_number(depth as f64)));
                } else {
                    let limit_m = (game.world.boundary_radius() - game.world.radius())
                        * vi_core::units::WORLD_VOXEL_SIZE_M;
                    if -depth > limit_m * 0.5 {
                        ui.label(format!("Altitude: {} m / {} m max", compact_number(-depth as f64), compact_number(limit_m as f64)));
                    } else {
                        ui.label(format!("Altitude: {} m", compact_number(-depth as f64)));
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
                    ui.label(RichText::new("Aimed object").strong().heading());
                    ui.horizontal(|ui| {
                        swatch(ui, mat.color);
                        ui.label(RichText::new(&mat.display_name).strong());
                    });
                    if let Some(desc) = game.machines.describe(&game.world, hit.cell) {
                        ui.label(compact_text(&desc));
                    } else {
                        let tier = if mat.hardness > crate::tools::HAND_DRILL_MAX_HARDNESS
                            && mat.state == vi_core::MaterialState::Solid
                        {
                            "  (needs Drill rig)"
                        } else {
                            ""
                        };
                        ui.label(format!(
                            "{:?}  density {}  hardness {}{tier}  price {} cr",
                            mat.state, compact_number(mat.density as f64), compact_number(mat.hardness as f64), compact_number(mat.price as f64)
                        ));
                        ui.label(format!(
                            "{} m below surface",
                            compact_number(game.depth_m(hit.cell.as_vec3() + glam::Vec3::splat(0.5)) as f64)
                        ));
                    }
                });
            });
    }

    if let Some((project, level)) = hud.pinned {
        let campaign = game.world_campaign();
        if campaign.research_level(project) != level || campaign.research_cost(project).is_err() {
            hud.pinned = None;
        }
    }
    if !show_debug && !game.research_menu_open && !game.rocket_menu_open {
        let width = (ctx.content_rect().width() * 0.29).clamp(195., 300.);
        egui::Area::new("player_goals".into())
            .anchor(Align2::RIGHT_TOP, [-22., 32.])
            .interactable(false)
            .show(ctx, |ui| {
                ui.set_width(width);
                ui.spacing_mut().item_spacing.y = 4.;
                let rocket = game.machines.rocket();
                if game.tutorial.step == Step::Complete {
                    player_objective(ui, game, rocket.as_ref(), hud.pinned);
                    ui.add_space(6.);
                }
                goal_line(ui, &format!("Баланс  {} кр.", objective_credits(game.machines.credits)), 14., AMBER);
                if let Some(rocket) = rocket {
                    if rocket.phase != RocketPhase::Loading {
                        rocket_panel(ui, cargo_ship_name(game), &rocket, &materials);
                    }
                    if matches!(rocket.phase, RocketPhase::Loading | RocketPhase::Closing) {
                        let contents = game.machines.rocket_contents();
                        if !contents.is_empty() {
                            cargo_list(ui, &materials, &contents, None);
                        }
                    }
                }
            });
    }

    let reveal_time = game.reward_reveal_started.elapsed().as_secs_f32();
    let reveal_index = (reveal_time / 2.5) as usize;
    if game.rocket_menu_open && reveal_index < game.reward_reveal.len() {
        egui::Area::new(egui::Id::new("reward_reveal")).order(egui::Order::Foreground).fixed_pos(egui::Pos2::ZERO).show(ctx, |ui| {
            let rect = ctx.content_rect();
            ui.allocate_rect(rect, egui::Sense::click_and_drag());
            ui.painter().rect_filled(rect, 0.0, Color32::from_black_alpha(245));
            let phase = (reveal_time % 2.5 / 0.4).min(1.0);
            ui.painter().text(rect.center() - egui::vec2(0.0, 65.0), Align2::CENTER_CENTER, "UPGRADE RECEIVED", egui::FontId::proportional(24.0), Color32::LIGHT_GREEN);
            ui.painter().text(rect.center(), Align2::CENTER_CENTER, &game.reward_reveal[reveal_index], egui::FontId::proportional(32.0 + phase * 16.0), Color32::WHITE);
            ctx.request_repaint();
        });
    } else if game.rocket_menu_open {
        if let Some(rocket) = game.machines.rocket() {
            egui::Window::new(cargo_ship_name(game))
                .auto_sized()
                .title_bar(false)
                .frame(egui::Frame::window(&ctx.global_style()).fill(Color32::from_rgb(15, 19, 27)).inner_margin(16.0))
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.set_width((ctx.content_rect().width() - 72.0).clamp(255.0, ROCKET_MENU_WIDTH));
                    egui::ScrollArea::vertical()
                        .max_height((ctx.content_rect().height() - 52.0).max(0.0))
                        .show(ui, |ui| rocket_menu(ui, game, &rocket, &materials, &mut hud.transfer_step, &mut hud.transfer_slot, &mut hud.sort_player_by_count, &mut actions));
                });
        }
    }

    if game.research_menu_open {
        egui::Window::new("Стол исследований").frame(panel_frame()).collapsible(false).resizable(false)
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
                ui.set_width((ctx.content_rect().width() - 70.0).clamp(250.0, 1150.0));
                egui::ScrollArea::vertical().max_height((ctx.content_rect().height() - 165.0).max(100.0))
                    .show(ui, |ui| {
                        research_tree(ui, game, &materials, &mut hud.pinned, &mut actions);
                        let analyzed = &game.world_campaign().research.analyzed;
                        let mut candidates: Vec<_> = game.tools.backpack.iter().chain(game.tools.shovel_load.iter())
                            .filter(|&(&id, &count)| count > 0 && id != vi_core::AIR && !materials.is_machine(id)
                                && !analyzed.contains(&materials.get(id).name))
                            .map(|(&id, _)| id)
                            .collect();
                        candidates.sort_unstable();
                        candidates.dedup();
                        if !candidates.is_empty() {
                            ui.separator();
                            ui.collapsing("Анализ образцов · 1 ед.", |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    for id in candidates {
                                        if ui.button(&materials.get(id).display_name).clicked() {
                                            actions.inventory_actions.push(InventoryAction::Analyze { material: id });
                                        }
                                    }
                                });
                            });
                        }
                    });
                if ui.button("Закрыть [E]").clicked() { actions.close_rocket_menu = true; }
            });
    }

    if game.drone_menu_open {
        let drone = &game.tools.drone;
        let capacity = crate::drone::Drone::capacity(game.world_campaign().research.storage);
        let total: u64 = drone.inventory.values().map(|&count| count as u64).sum();
        egui::Window::new("МУЛ — инвентарь").collapsible(false).resizable(false)
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
                ui.label(if capacity == u32::MAX { format!("Ресурсы: {total} / ∞") } else { format!("Ресурсы: {total} / {capacity}") });
                egui::ScrollArea::vertical().max_height((ctx.content_rect().height() - 140.0).max(100.0)).show(ui, |ui| {
                    ui.columns(2, |columns| {
                        let ui = &mut columns[0];
                        ui.strong("Груз");
                        for (&id, &count) in &drone.inventory {
                            ui.horizontal(|ui| {
                                ui.label(format!("{}: {count}", materials.get(id).display_name));
                                if ui.button("Забрать").clicked() { actions.inventory_actions.push(crate::tools::InventoryAction::DroneTake { material: id, count: u32::MAX }); }
                            });
                        }
                        let ui = &mut columns[1];
                        ui.strong("Разрешить сбор");
                        for material in materials.iter().filter(|material| materials.is_granular(material.id)) {
                            let mut allowed = drone.allowed.contains(&material.id);
                            let name = material.display_name.as_str();
                            if ui.checkbox(&mut allowed, name).changed() {
                                actions.inventory_actions.push(crate::tools::InventoryAction::DroneFilter { material: material.id, allowed });
                            }
                        }
                    });
                });
                if ui.button("Закрыть [E]").clicked() { actions.close_rocket_menu = true; }
            });
    }

    if let Some(cell) = game.machine_menu_cell {
        if let Some(inventory) = game.machines.inventory_at(cell) {
            egui::Window::new("Machine inventory").auto_sized().collapsible(false).resizable(false)
                .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| { ui.set_width((ctx.content_rect().width() - 72.0).clamp(255.0, MACHINE_MENU_WIDTH)); egui::ScrollArea::vertical().max_height((ctx.content_rect().height() - 80.0).max(0.0)).show(ui, |ui| machine_menu(ui, game, &inventory, &materials, &mut hud.transfer_step, &mut hud.transfer_slot, &mut hud.sort_player_by_count, &mut hud.sort_object_by_count, &mut actions)); });
        } else { actions.close_rocket_menu = true; }
    }

    if let Some(endpoint) = game.rail_depot_menu {
        egui::Window::new("Депо монорельса").auto_sized().collapsible(false).resizable(false)
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
                if let Some(status) = game.machines.rail_depot_status(endpoint) {
                    let waiting = game.machines.rail_depot_carts(endpoint);
                    let removable = waiting.iter().filter(|cart| cart.cargo.is_empty()).map(|cart| cart.id).min();
                    depot_cart_slot(ui, status, endpoint, removable, &mut actions);
                    ui.separator();
                    ui.label(format!("Ожидают: {} / {}   Занято и зарезервировано: {}", status.waiting, status.capacity, status.reserved));
                    if status.blocked_with_cargo { ui.label("Внимание: приёмник не принимает груз"); }
                    if status.waiting >= status.capacity { ui.label("Депо заполнено"); }
                    for cart in waiting {
                        let amount: u32 = cart.cargo.values().sum();
                        ui.horizontal(|ui| {
                            ui.label(format!("Вагонетка {}: {amount} / {}", cart.id, vi_machines::rail::CART_CAPACITY));
                            ui.label(rail_wait_label(game.machines.rail_cart_wait(cart)));
                        });
                    }
                } else { ui.label("Подключение к депо снято"); }
                if ui.button("Закрыть [E]").clicked() { actions.close_rocket_menu = true; }
            });
    }

    if game.build_menu_open {
        construction_menu(ctx, game, &mut actions);
    }
    let controlled = game.controlled_rig();
    if !game.menu_open() && controlled.is_none() {
        jetpack_gauge(ctx, game);
        tool_fill_gauge(ctx, game, &mut actions);
    }
    if !game.menu_open() {
        egui::Area::new(egui::Id::new("toolbar")).anchor(Align2::CENTER_BOTTOM, [0.0, -12.0]).show(ctx, |ui| {
            if let Some(rig) = controlled {
                hud_frame().show(ui, |ui| {
                    ui.strong(rig.kind.display_name());
                    if rig.kind.is_excavator() {
                        ui.add(egui::ProgressBar::new(rig.bucket_fill).desired_width(160.0)
                            .text(format!("Заполнение ковша: {:.0}%", rig.bucket_fill * 100.0)));
                        ui.label("W/S  Вылет ковша     A/D  Поворот     Space/Ctrl  Поднять/опустить     E  Выйти");
                    } else {
                        ui.label("W/S  Вперёд и назад     ЛКМ  Копать     E  Выйти");
                    }
                });
            } else {
                hand_toolbar(ui, game, &mut actions);
            }
        });
    }

    let show_interaction = !game.arriving() && !game.menu_open() && controlled.is_none()
        && !matches!(game.tools.tool, Tool::Build(_) | Tool::Rail(_));
    if let Some(rig) = game.aimed_rig().filter(|_| show_interaction).and_then(|id| game.machines.rig_pose(id)) {
        egui::Area::new(egui::Id::new("rig_hint")).anchor(Align2::CENTER_CENTER, [0.0, 28.0]).show(ctx, |ui| {
            hud_frame().show(ui, |ui| {
                ui.strong("[E] Управлять    [I] Инвентарь");
                if rig.kind.is_excavator() { ui.add(egui::ProgressBar::new(rig.bucket_fill).desired_width(160.0).text(format!("Заполнение ковша: {:.0}%", rig.bucket_fill * 100.0))); }
            });
        });
    } else if show_interaction && game.aimed_reward().is_some() {
        egui::Area::new(egui::Id::new("reward_hint"))
            .anchor(Align2::CENTER_CENTER, [0.0, 28.0])
            .show(ctx, |ui| {
                if let Some((_, title)) = game.aimed_reward() {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.label(RichText::new(format!("[E] Pick up {title}")).strong().color(Color32::WHITE));
                    });
                }
            });
    } else if show_interaction && game.drone_in_reach() {
        egui::Area::new(egui::Id::new("drone_hint")).anchor(Align2::CENTER_CENTER, [0.0, 28.0]).show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| { ui.label(RichText::new("[E] Инвентарь МУЛа").strong().color(Color32::WHITE)); });
        });
    } else if show_interaction && game.research_table_in_reach() {
        egui::Area::new(egui::Id::new("research_hint")).anchor(Align2::CENTER_CENTER, [0.0, 28.0]).show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| { ui.label(RichText::new("[E] Стол исследований").strong().color(Color32::WHITE)); });
        });
    } else if show_interaction && game.rocket_in_reach() {
        egui::Area::new(egui::Id::new("rocket_hint"))
            .anchor(Align2::CENTER_CENTER, [0.0, 28.0])
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.label(RichText::new(format!("[E] {}", cargo_ship_name(game))).strong().color(Color32::WHITE));
                });
            });
    }

    else if show_interaction {
        if game.aimed_rail_depot().is_some() {
            egui::Area::new(egui::Id::new("depot_hint")).anchor(Align2::CENTER_CENTER, [0.0, 28.0]).show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| { ui.label(RichText::new("[E] Депо").strong().color(Color32::WHITE)); });
            });
        } else if let Some(inventory) = game.machine_in_reach() {
            egui::Area::new(egui::Id::new("machine_hint")).anchor(Align2::CENTER_CENTER, [0.0, 28.0]).show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| { ui.label(RichText::new(format!("[E] Склад · {}", inventory.kind.display_name())).strong().color(Color32::WHITE)); });
            });
        }
    }

    // Row readout under the crosshair while building.
    if let (Tool::Build(kind), false, None) = (game.tools.tool, game.menu_open(), controlled) {
        let readout = game.build_plan().map(|plan| {
            let line = plan.line;
            let blocks = line.count;
            let text = match kind {
                _ if blocks > 1 => {
                    format!("{} x {blocks}   (click to set the end of the row)", kind.display_name())
                }

                _ => kind.display_name().to_string(),
            };
            let cost = game.machines.line_cost(&line);
            let check = game.build_check(&line);
            let terrain_blocked = check == Err(vi_machines::PlaceError::TooMuchTerrain);
            let air_blocked = check == Err(vi_machines::PlaceError::TooMuchAir);
            let verdict = if plan.in_air { crate::build_pose::BuildVerdict::Forbidden } else { game.build_verdict(&line) };
            let pose = if plan.held && kind == vi_machines::MachineKind::Platform {
                "Held   [H] release  [Arrows] move".to_string()
            } else if plan.held {
                "Held   [H] release  [Arrows] move  [PgUp/PgDn] height  (Ctrl: 0.5 m)".to_string()
            } else if plan.snapped_to_building {
                "Snapped to a building".to_string()
            } else if plan.lift_m > 0.0 {
                format!("Autolift +{:.2} m", plan.lift_m)
            } else {
                "[H] hold   [Wheel] rotate   [Ctrl] grid".to_string()
            };
            (text, plan.grid_aligned, cost, terrain_blocked, air_blocked, verdict, pose, plan.in_air)
        });
        if let Some((text, grid_aligned, cost, terrain_blocked, air_blocked, verdict, pose, in_air)) = readout {
            egui::Area::new(egui::Id::new("build_size"))
                .anchor(Align2::CENTER_CENTER, [0.0, 28.0])
                .show(ctx, |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        if game.tools.supports_modes() {
                            ui.label(RichText::new(format!("Mode: {}   [R]", game.tools.build_mode.label())).strong().color(Color32::LIGHT_BLUE));
                        }
                        ui.label(RichText::new(text).strong().color(Color32::WHITE));
                        let affordable = cost <= game.machines.credits;
                        let colour = if affordable { Color32::LIGHT_GREEN } else { Color32::LIGHT_RED };
                        let note = if !game.world_campaign().unlocked(kind) {
                            " (locked)"
                        } else if !affordable {
                            " (not enough credits)"
                        } else {
                            ""
                        };
                        ui.label(RichText::new(format!("Cost: {} cr{note}", compact_number(cost as f64))).color(colour));
                        if terrain_blocked {
                            ui.label(RichText::new(format!(
                                "Over {:.0}% of it would sink into the terrain: clear the area first",
                                vi_machines::MAX_BURIED_FRACTION * 100.0
                            )).color(Color32::LIGHT_RED));
                        }
                        if air_blocked {
                            ui.label(RichText::new(format!(
                                "Over {:.0}% of the base would hang in the air: level it with a foundation",
                                vi_machines::MAX_AIR_FRACTION * 100.0
                            )).color(Color32::LIGHT_RED));
                        }
                        match verdict {
                            crate::build_pose::BuildVerdict::Warning => {
                                ui.label(RichText::new("Crosses another building").color(Color32::YELLOW));
                            }
                            crate::build_pose::BuildVerdict::Forbidden if in_air => {
                                ui.label(RichText::new("Cannot build in the air: aim at the ground or a foundation").color(Color32::LIGHT_RED));
                            }
                            crate::build_pose::BuildVerdict::Forbidden if !terrain_blocked && !air_blocked => {
                                ui.label(RichText::new("Cannot build here").color(Color32::LIGHT_RED));
                            }
                            _ => {}
                        }
                        if grid_aligned {
                            ui.label(RichText::new("Grid aligned").color(Color32::LIGHT_GREEN));
                        } else {
                            ui.label(RichText::new("Free placement").weak());
                        }
                        ui.label(RichText::new(pose).weak());
                    });
                });
        }
    }

    if let Some(rocket) = game.machines.rocket() {
        if hud.rocket_flights.is_some_and(|seen| rocket.flights > seen) {
            hud.notify(
                format!(
                    "{} is back: +{} cr for the cargo",
                    cargo_ship_name(game), compact_number(rocket.last_payment as f64)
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
                        ui.label(RichText::new(compact_text(text)).color(Color32::from_rgb(255, 220, 120)));
                    });
                });
        }
    }

    if let Some(status) = generating {
        egui::Area::new("loading_status".into()).order(egui::Order::Foreground)
            .anchor(Align2::CENTER_CENTER, [0.0, 40.0]).show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| { ui.label(RichText::new(status).strong().size(18.0)); });
            });
        // A small dotted spinner replaces the crosshair while a world is loading.
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("loading spinner"),
        ));
        let c = ctx.content_rect().center();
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
        let c = ctx.content_rect().center();
        let stroke = egui::Stroke::new(1.5_f32, Color32::from_white_alpha(220));
        painter.line_segment([c - egui::vec2(8.0, 0.0), c + egui::vec2(8.0, 0.0)], stroke);
        painter.line_segment([c - egui::vec2(0.0, 8.0), c + egui::vec2(0.0, 8.0)], stroke);
    }

    tutorial_overlay(ctx, game);
    if tutorial_skip_available(generating, game.tutorial.step) {
        actions.skip_tutorial = tutorial_skip_button(ctx);
    } else {
        // Time while the control is unavailable must not complete a later hold.
        reset_tutorial_skip_hold(ctx);
    }
    actions
}

/// Loading label while only pipelines compile; the world is already playable then.
pub const PREPARING_RENDERER: &str = "Preparing renderer";

/// The skip control is live during the lesson, even while pipelines are still compiling.
/// NOTE: only world generation and handover hide it; a long shader warm-up used to block the skip key.
fn tutorial_skip_available(loading: Option<&str>, step: crate::tutorial::Step) -> bool {
    step != crate::tutorial::Step::Complete && loading.is_none_or(|text| text == PREPARING_RENDERER)
}

pub(crate) fn reset_tutorial_skip_hold(ctx: &egui::Context) {
    ctx.data_mut(|data| data.remove::<f64>(egui::Id::new("tutorial_skip_hold_started")));
}

/// Top-left hold-to-confirm control that ends the tutorial.
fn tutorial_skip_button(ctx: &egui::Context) -> bool {
    const HOLD_SECONDS: f64 = 2.0;
    let id = egui::Id::new("tutorial_skip_hold_started");
    let now = ctx.input(|input| input.time);
    let held = ctx.input(|input| input.key_down(egui::Key::Backspace));
    let started = if held {
        let started = ctx.data_mut(|data| data.get_temp::<f64>(id)).unwrap_or(now);
        ctx.data_mut(|data| data.insert_temp(id, started));
        Some(started)
    } else {
        reset_tutorial_skip_hold(ctx);
        None
    };
    let progress = started.map_or(0.0, |start| ((now - start) / HOLD_SECONDS).clamp(0.0, 1.0) as f32);
    let completed = progress >= 1.0;
    egui::Area::new("tutorial_skip".into()).order(egui::Order::Foreground)
        .anchor(Align2::LEFT_TOP, [10.0, 10.0]).show(ctx, |ui| {
            egui::Frame::new().fill(Color32::from_black_alpha(190))
                .stroke(egui::Stroke::new(1.5, Color32::from_rgb(255, 205, 55)))
                .corner_radius(6.0).inner_margin(egui::Margin::symmetric(10, 7)).show(ui, |ui| {
                    ui.set_min_width(190.0);
                    ui.label(RichText::new("Hold Backspace to skip tutorial").strong().size(15.0).color(Color32::WHITE));
                    ui.add(egui::ProgressBar::new(progress).desired_width(190.0));
                });
        });
    completed
}

#[cfg(all(test, debug_assertions))]
mod live_playtime_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn in_game_clock_shows_seconds_and_accumulated_hours() {
        assert_eq!(debug_playtime_label(Duration::from_secs(0)), "00:00:00");
        assert_eq!(debug_playtime_label(Duration::from_secs(3_661)), "01:01:01");
        assert_eq!(debug_playtime_label(Duration::from_secs(360_001)), "100:00:01");
    }
}

#[cfg(test)]
mod player_objective_tests {
    use super::{credit_objective, objective_credits, CreditObjective, CreditProgress};

    #[test]
    fn sales_objective_uses_current_balance_after_spending() {
        let credit = CreditProgress { record: 300.0, next_milestone: 400.0, pending: 0 };
        assert_eq!(
            credit_objective(&credit, 100.0, false, false),
            CreditObjective::Sell { target: 400.0, remaining: 300.0, progress: 0.25 }
        );
    }

    #[test]
    fn queued_choices_take_priority_when_offers_are_available() {
        let credit = CreditProgress { record: 800.0, next_milestone: 1600.0, pending: 3 };
        assert_eq!(credit_objective(&credit, 100.0, true, false), CreditObjective::Choose { pending: 3 });
        assert_eq!(credit_objective(&credit, 100.0, false, false), CreditObjective::NoOffers);
    }

    #[test]
    fn maxed_equipment_stops_promising_new_choices() {
        assert_eq!(credit_objective(&CreditProgress::default(), 100.0, false, true), CreditObjective::NoOffers);
    }

    #[test]
    fn sub_credit_remainder_stays_visible() {
        assert_eq!(objective_credits(0.001), "менее 0,01");
        assert_eq!(objective_credits(0.25), "0,25");
        assert_eq!(objective_credits(199.75), "199,75");
        assert_eq!(objective_credits(200.0), "200");
    }

}

#[cfg(test)]
mod compact_number_tests {
    use super::{compact_number, compact_text};

    #[test]
    fn formats_three_significant_digits_and_promotes_rounded_values() {
        for (value, expected) in [(0.0, "0"), (12.0, "12"), (999.0, "999"), (999.9, "1K"),
            (102400.0, "102K"), (12478.0, "12.5K"), (999500.0, "1M"),
            (1234567.0, "1.23M"), (-1234567890.0, "-1.23B"), (0.012345, "0.0123")] {
            assert_eq!(compact_number(value), expected);
        }
    }

    #[test]
    fn formats_gameplay_messages_without_losing_punctuation() {
        assert_eq!(compact_text("Stored 12478 units; cost 1250000 cr."), "Stored 12.5K units; cost 1.25M cr.");
    }

    #[test]
    fn construction_status_reaches_the_target_panel_unchanged() {
        assert_eq!(compact_text("Drill: building, 40%"), "Drill: building, 40%");
    }
}

/// Depot menu text for a waiting cart; `None` means it is in motion.
fn rail_wait_label(wait: Option<vi_machines::rail::RailWait>) -> &'static str {
    use vi_machines::rail::RailWait;
    match wait {
        Some(RailWait::DepotFull) => "Ожидает: депо заполнено",
        Some(RailWait::TrackBusy) => "Ожидает: путь занят",
        Some(RailWait::NoCargo) => "Ожидает груз",
        Some(RailWait::ReceiverFull) => "Ожидает: приёмник не принимает груз",
        None => "В движении",
    }
}

#[test]
fn depot_slot_paints_cart_only_when_line_count_is_nonzero() {
    use vi_machines::rail::{RailDepotStatus, RailEndpoint};
    let ctx=egui::Context::default();
    let screen=egui::Rect::from_min_size(egui::Pos2::ZERO,egui::vec2(640.0,480.0));
    let endpoint=RailEndpoint::Port { machine:1,kind:vi_machines::PortKind::Output };
    for count in [0,3,7,0] {
        let status=RailDepotStatus {capacity:7,line_count:count,line_capacity:7,complete_line:true,
            waiting:0,reserved:0,blocked_with_cargo:false};
        let mut actions=HudActions::default();
        let mut output=ctx.run_ui(egui::RawInput {screen_rect:Some(screen),..Default::default()},|ui| {
            depot_cart_slot(ui,status,endpoint,None,&mut actions);
        });
        output.textures_delta.clear();
        let atlas=ctx.data(|d| d.get_temp::<egui::TextureHandle>(egui::Id::new("catalog_models")));
        let wagon=atlas.is_some_and(|atlas|output.shapes.iter().any(|item| matches!(&item.shape,egui::Shape::Mesh(mesh) if mesh.texture_id==atlas.id())));
        assert_eq!(wagon,count>0,"count={count}: cart icon must follow the full line, not waiting count");
        let text=|label:&str|output.shapes.iter().any(|item|matches!(&item.shape,egui::Shape::Text(t) if t.galley.text()==label));
        assert!(text("/7") && text(&count.to_string()) && text(&format!("{count} / 7")));
        assert!(actions.inventory_actions.is_empty());
    }
}

#[test]
fn catalog_and_research_paint_visible_model_previews() {
    use vi_world::test_util::{load_config, load_materials};
    let game = Game::new(load_config(256), load_materials()).unwrap();
    let ctx = egui::Context::default();
    let mut actions = HudActions::default();
    let mut pinned = None;
    for width in [960.0, 1280.0] {
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, 620.0));
        for research in [false, true] {
            for pass in 0..3 {
                let mut output = ctx.run_ui(egui::RawInput { screen_rect: Some(screen), ..Default::default() }, |ui| {
                    if research {
                        research_tree(ui, &game, game.world.materials(), &mut pinned, &mut actions);
                    } else {
                        ctx.data_mut(|d| d.insert_temp(egui::Id::new("construction_catalog"), Tool::Rail(crate::tools::RailTool::Track)));
                        construction_menu(&ctx, &game, &mut actions);
                    }
                });
                output.textures_delta.clear();
                if pass < 2 { continue; }
                let atlas = ctx.data(|d| d.get_temp::<egui::TextureHandle>(egui::Id::new("catalog_models"))).unwrap();
                let previews = output.shapes.iter().filter(|item| {
                    matches!(&item.shape, egui::Shape::Mesh(mesh) if mesh.texture_id == atlas.id()
                        && screen.contains_rect(mesh.calc_bounds()) && item.clip_rect.intersects(mesh.calc_bounds()))
                }).count();
                assert!(previews >= if research { 10 } else { 5 }, "width={width}, research={research}, previews={previews}");
            }
        }
    }
}

#[test]
fn building_catalog_cards_and_details_use_the_same_real_model_tiles() {
    use vi_world::test_util::{load_config, load_materials};
    let game = Game::new(load_config(256), load_materials()).unwrap();
    for (width, height) in [(960.0, 620.0), (1280.0, 720.0)] {
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, height));
        for (kind, column) in [(MachineKind::Platform, 0), (MachineKind::Container, 1)] {
            let ctx = egui::Context::default();
            let mut actions = HudActions::default();
            for pass in 0..3 {
                let mut output = ctx.run_ui(egui::RawInput { screen_rect: Some(screen), ..Default::default() }, |_| {
                    ctx.data_mut(|d| d.insert_temp(egui::Id::new("construction_catalog"), Tool::Build(kind)));
                    construction_menu(&ctx, &game, &mut actions);
                });
                output.textures_delta.clear();
                if pass < 2 { continue; }
                let atlas = ctx.data(|d| d.get_temp::<egui::TextureHandle>(egui::Id::new("catalog_models"))).unwrap();
                let uv = egui::Rect::from_min_size(egui::pos2(column as f32 * 0.25, 0.0), egui::Vec2::splat(0.25));
                let previews: Vec<_> = output.shapes.iter().filter_map(|item| {
                    let egui::Shape::Mesh(mesh) = &item.shape else { return None };
                    if mesh.texture_id != atlas.id() || mesh.vertices.is_empty() { return None; }
                    let bounds = mesh.calc_bounds();
                    if !screen.contains_rect(bounds) || !item.clip_rect.intersects(bounds) { return None; }
                    let actual_uv = egui::Rect::from_points(&mesh.vertices.iter().map(|v| v.uv).collect::<Vec<_>>());
                    (actual_uv == uv).then_some(bounds)
                }).collect();
                assert_eq!(previews.len(), 2, "{kind:?} must use tile {column} in both card and details at width={width}");
                assert!((previews[0].center().x - previews[1].center().x).abs() > 40.0,
                    "{kind:?} card and details must occupy separate visible regions");
            }
        }
    }
}

#[cfg(test)]
mod perf_panel_tests {
    use super::*;
    use crate::perf_view::PerfPage;

    fn panel_rect(output:&egui::FullOutput)->egui::Rect {
        output.shapes.iter().flat_map(|item| match &item.shape{egui::Shape::Vec(shapes)=>shapes.as_slice(),shape=>std::slice::from_ref(shape)})
            .find_map(|shape|match shape {egui::Shape::Rect(r) if r.fill==Color32::from_rgba_unmultiplied(16,17,20,230)=>Some(r.rect),_=>None})
            .expect("F3 fixed rectangle")
    }
    fn assert_visible(output:&egui::FullOutput,panel:egui::Rect,screen:egui::Rect,label:&str) {
        let item=output.shapes.iter().find(|item|matches!(&item.shape,egui::Shape::Text(t) if t.galley.text()==label))
            .unwrap_or_else(||panic!("missing F3 label {label:?}"));
        let rect=item.shape.visual_bounding_rect();
        assert!(item.clip_rect.intersect(screen).intersect(panel).expand(1.0).contains_rect(rect),"clipped {label:?}: {rect:?}, clip {:?}, panel {panel:?}",item.clip_rect);
    }

    #[test]
    fn perf_panel_is_stable_across_samples_modes_pages_and_viewports() {
        for (width,height) in [(1280.0,720.0),(1920.0,1080.0),(2560.0,1440.0)] {
            let ctx=egui::Context::default(); let mut hud=HudState::new(); let history=VecDeque::new();
            let screen=egui::Rect::from_min_size(egui::Pos2::ZERO,egui::vec2(width,height));
            let mut reference=None;
            let debug_views = ["default", "Light: Sky Visibility", "Ray Traversal Cost", "Active Chunks", "Light: Cast Shadow", "Wireframe", "Light: Sun Diffuse", "Light: Sky Ambient", "Normals", "Traversal Tree"];
            for i in 0..10 {
                hud.debug_view=debug_views[i];
                hud.perf=if i<2 {Default::default()}else{crate::profiling::PerfSnapshot::demo()};
                if i==3 { hud.perf.sim_ticks=0; hud.perf.gpu.latest=None; hud.hardware.gpu_memory_bytes=Some(4_000_000_000_000); }
                if i==4 { hud.perf.gpu.latest=Some(vi_render::PassTimes{rt_trace:400.0,rt_shadow:20.0,frame:900.0,..Default::default()}); hud.perf.cpu.gpu_upload_prep_ms=2000.0; }
                hud.perf_page=match i{5|6=>PerfPage::GpuPasses,7|8=>PerfPage::UploadBreakdown,9=>PerfPage::UploadCounters,_=>PerfPage::Overview};
                let mut output=ctx.run_ui(egui::RawInput{screen_rect:Some(screen),time:Some(i as f64),..Default::default()},|ui|perf_window(ui.ctx(),&mut hud,&history,Some((false,60))));
                output.textures_delta.clear();
                if i==0 {continue;}
                let panel=panel_rect(&output);
                assert!(screen.expand(1.0).contains_rect(panel),"panel outside viewport: {panel:?}");
                assert!((panel.top()-screen.top()).abs()<1.0&&(panel.bottom()-screen.bottom()).abs()<1.0);
                if let Some(first)=reference {assert_eq!(panel,first,"F3 panel changed size/position when data changed");} else {reference=Some(panel);}
                let visible=match hud.perf_page {
                    PerfPage::Overview=>vec!["FPS","TPS","CPU","GPU","VRAM","RAM","World lighting / combined","UI","Other tick work"],
                    PerfPage::GpuPasses=>vec!["Voxel World","Vortex"],
                    PerfPage::UploadBreakdown=>vec!["GPU upload prep (last sync)","GPU upload prep (last sync)","Explicit device wait"],
                    PerfPage::UploadCounters=>vec!["Upload & streaming counters • last sync"],
                };
                for label in visible {assert_visible(&output,panel,screen,label);}
                let label=format!("View: {}  |  Alt+F3", hud.debug_view);
                assert_visible(&output,panel,screen,&label);
                let title=output.shapes.iter().find(|item| matches!(&item.shape,egui::Shape::Text(t) if t.galley.text()=="Voxel Industry · Performance")).unwrap().shape.visual_bounding_rect();
                let view=output.shapes.iter().find(|item| matches!(&item.shape,egui::Shape::Text(t) if t.galley.text()==label)).unwrap().shape.visual_bounding_rect();
                assert!(title.right()<view.left(),"header text overlapped: {label}");
            }
        }
    }

    #[test]
    #[ignore = "requires a native GPU; optional VI_PERF_PANEL_CAPTURE PNG"]
    fn perf_panel_native_gpu_capture() {
        let gpu=pollster::block_on(vi_render::Gpu::new(vi_render::GraphicsBackend::Auto.instance(),None)).unwrap();
        eprintln!("F3 capture adapter: {:?}",gpu.adapter.get_info());
        let (width,height)=(1280,720);
        let format=wgpu::TextureFormat::Rgba8UnormSrgb;
        let tex=gpu.device.create_texture(&wgpu::TextureDescriptor {label:Some("F3 layout capture"),
            size:wgpu::Extent3d{width,height,depth_or_array_layers:1},mip_level_count:1,sample_count:1,
            dimension:wgpu::TextureDimension::D2,format,usage:wgpu::TextureUsages::RENDER_ATTACHMENT|wgpu::TextureUsages::COPY_SRC,view_formats:&[]});
        let view=tex.create_view(&Default::default());
        let ctx=egui::Context::default();
        let mut renderer=egui_wgpu::Renderer::new(&gpu.device,format,egui_wgpu::RendererOptions{dithering:false,..Default::default()});
        let mut hud=HudState::new(); hud.fps=45.0;hud.tps=30.0;hud.perf=crate::profiling::PerfSnapshot::demo();
        hud.perf.frame_ms=crate::profiling::Percentiles{p50:22.0,p95:24.0,p99:25.0,max:29.0};
        hud.perf.critical_path_ms=crate::profiling::Percentiles{p50:8.1,p95:9.2,p99:10.0,max:10.8};
        hud.perf.cpu=crate::profiling::FrameCpu{game_update_ms:1.0,world_apply_ms:0.3,gpu_upload_prep_ms:3.0,model_prepare_ms:0.3,render_encode_ms:2.3,ui_ms:1.2};
        hud.perf.gpu.latest=Some(vi_render::PassTimes{frame:7.0,world:2.8,rt_trace:1.2,smoke:2.1,particles:0.4,composite:0.2,models:0.1,viewmodels:0.1,..Default::default()});
        hud.hardware.cpu_game=Some(27.5); hud.hardware.gpu_game=Some(68.0);
        hud.hardware.gpu_memory_bytes=Some(2_300_000_000); hud.hardware.process_memory_bytes=Some(1_900_000_000);
        let history:VecDeque<_>=(0..100).map(|i|crate::profiling::FrameSample{frame_ms:22.0+2.0*(i as f32*0.3).sin(),cpu_ms:Some(8.0),gpu_ms:Some(7.0)}).collect();
        let screen_rect=egui::Rect::from_min_size(egui::Pos2::ZERO,egui::vec2(width as f32,height as f32));
        let mut output=None;
        for i in 0..3 {
            let mut out=ctx.run_ui(egui::RawInput{screen_rect:Some(screen_rect),time:Some(i as f64),..Default::default()},|ui|perf_window(ui.ctx(),&mut hud,&history,Some((false,0))));
            for (id,deltas) in &out.textures_delta.set { for delta in deltas { renderer.update_texture(&gpu.device,&gpu.queue,*id,delta); } }
            for id in &out.textures_delta.free { renderer.free_texture(id); }
            out.textures_delta.clear();
            output=Some(out);
        }
        let out=output.unwrap(); let panel=panel_rect(&out); assert_visible(&out,panel,screen_rect,"Other tick work");
        let primitives=ctx.tessellate(out.shapes,out.pixels_per_point);
        let screen=egui_wgpu::ScreenDescriptor{size_in_pixels:[width,height],pixels_per_point:out.pixels_per_point};
        let mut encoder=gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor{label:Some("F3 capture")});
        let extra=renderer.update_buffers(&gpu.device,&gpu.queue,&mut encoder,&primitives,&screen);
        let pass=encoder.begin_render_pass(&wgpu::RenderPassDescriptor {multiview_mask:None,label:Some("F3 capture"),
            color_attachments:&[Some(wgpu::RenderPassColorAttachment{depth_slice:None,view:&view,resolve_target:None,ops:wgpu::Operations{load:wgpu::LoadOp::Clear(wgpu::Color{r:0.11,g:0.14,b:0.20,a:1.0}),store:wgpu::StoreOp::Store}})],
            depth_stencil_attachment:None,timestamp_writes:None,occlusion_query_set:None});
        renderer.render(&mut pass.forget_lifetime(),&primitives,&screen);
        gpu.queue.submit(extra.into_iter().chain(std::iter::once(encoder.finish())));
        let pixels=vi_render::read_texture_rgba8(&gpu,&tex).unwrap();
        assert_eq!(pixels.len(),(width*height*4) as usize);
        let bright=pixels.chunks_exact(4).filter(|p|p[0]>210&&p[1]>210&&p[2]>210).count();
        assert!(bright>1000,"no readable rendered text: only {bright} bright pixels");
        if let Some(path)=std::env::var_os("VI_PERF_PANEL_CAPTURE") {image::save_buffer(path,&pixels,width,height,image::ColorType::Rgba8).unwrap();}
    }

}

#[cfg(test)]
mod tutorial_skip_tests {
    use super::{reset_tutorial_skip_hold, tutorial_skip_available, tutorial_skip_button, tutorial_caption_job, PREPARING_RENDERER};

    #[test]
    fn tutorial_caption_reveals_characters_without_changing_layout() {
        let ctx = egui::Context::default();
        let text = "Луна 🌕 — welcome";
        let elapsed = 2.1 / crate::tutorial::CAPTION_CHARS_PER_SECOND;
        let early = tutorial_caption_job(text, elapsed, 240.0);
        let finished = tutorial_caption_job(text, crate::tutorial::reading_time(text), 240.0);
        assert_eq!(early.text, text);
        assert_eq!(finished.text, text);
        let visible = &text[..early.sections[0].byte_range.end.0];
        assert_eq!(visible, "Лу");
        assert_eq!(early.sections[0].format.color, egui::Color32::WHITE);
        assert_eq!(early.sections[1].format.color, egui::Color32::TRANSPARENT);
        let mut sizes = None;
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            sizes = Some((ui.painter().layout_job(early.clone()).size(), ui.painter().layout_job(finished.clone()).size()));
        });
        output.textures_delta.clear();
        let (early_size, final_size) = sizes.unwrap();
        assert_eq!(early_size, final_size);
    }
    use crate::tutorial::Step;

    #[test]
    fn skip_stays_available_while_renderer_prepares() {
        assert!(tutorial_skip_available(None, Step::Descent));
        assert!(tutorial_skip_available(Some(PREPARING_RENDERER), Step::Descent));
        assert!(!tutorial_skip_available(Some("Generating a new moon… [F2]"), Step::Descent));
        assert!(!tutorial_skip_available(None, Step::Complete));
    }

    fn prompt_is_backspace(shape: &egui::Shape) -> bool {
        match shape {
            egui::Shape::Text(text) => text.galley.text() == "Hold Backspace to skip tutorial",
            egui::Shape::Vec(shapes) => shapes.iter().any(prompt_is_backspace),
            _ => false,
        }
    }

    fn frame(ctx: &egui::Context, time: f64, event: Option<(egui::Key, bool)>, available: bool) -> (bool, bool) {
        let mut raw = egui::RawInput {
            time: Some(time),
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 720.0))),
            ..Default::default()
        };
        // One press and one release, as delivered by the window event loop;
        // intervening frames retain the key state without manufactured repeats.
        if let Some((key, pressed)) = event {
            raw.events.push(egui::Event::Key {
                key, physical_key: Some(key), pressed, repeat: false, modifiers: egui::Modifiers::NONE,
            });
        }
        let mut done = false;
        let mut out = ctx.run_ui(raw, |ui| {
            if available { done = tutorial_skip_button(ui.ctx()); }
            else { reset_tutorial_skip_hold(ui.ctx()); }
        });
        out.textures_delta.clear();
        (done, out.shapes.iter().any(|item| prompt_is_backspace(&item.shape)))
    }

    #[test]
    fn holding_backspace_completes_skip() {
        let ctx = egui::Context::default();
        assert!(!frame(&ctx, 0.0, Some((egui::Key::Backspace, true)), true).0);
        assert!(!frame(&ctx, 0.5, None, true).0);
        assert!(frame(&ctx, 2.5, None, true).0);
    }

    #[test]
    fn enter_does_not_skip_and_the_rendered_prompt_identifies_backspace() {
        let ctx = egui::Context::default();
        assert!(!frame(&ctx, 0.0, Some((egui::Key::Enter, true)), true).0);
        let (done, prompt) = frame(&ctx, 3.0, None, true);
        assert!(!done, "holding Enter must never skip the tutorial");
        assert!(prompt, "the rendered prompt must identify Backspace");
    }

    #[test]
    fn releasing_backspace_restarts_the_hold() {
        let ctx = egui::Context::default();
        assert!(!frame(&ctx, 0.0, Some((egui::Key::Backspace, true)), true).0);
        assert!(!frame(&ctx, 1.0, Some((egui::Key::Backspace, false)), true).0);
        assert!(!frame(&ctx, 3.0, Some((egui::Key::Backspace, true)), true).0);
        assert!(!frame(&ctx, 4.5, None, true).0);
        assert!(frame(&ctx, 5.1, None, true).0);
    }

    #[test]
    fn hiding_the_control_discards_the_incomplete_hold() {
        let ctx = egui::Context::default();
        assert!(!frame(&ctx, 0.0, Some((egui::Key::Backspace, true)), true).0);
        assert!(!frame(&ctx, 1.0, None, false).0);
        assert!(!frame(&ctx, 3.0, None, true).0);
        assert!(frame(&ctx, 5.1, None, true).0);
    }
}

#[cfg(test)]
mod research_objective_tests {
    use super::*;
    use vi_machines::progression::CampaignProgress;

    fn materials() -> MaterialRegistry {
        MaterialRegistry::from_ron_str(include_str!("../../../assets/materials.ron")).unwrap()
    }

    #[test]
    fn pinned_project_takes_priority_until_its_selected_level_is_finished() {
        let materials = materials();
        let mut campaign = CampaignProgress::default();
        let pinned = Some((ResearchProject::Building(MachineKind::Platform), 0));
        let platform = research_objective_for(&campaign, &materials, pinned, false, |_| 0).unwrap();
        assert!(platform.title.contains("Фундамент"));

        campaign.grant(Reward::Building(MachineKind::Platform));
        let fallback = research_objective_for(&campaign, &materials, pinned, false, |_| 0).unwrap();
        assert!(fallback.title.contains("Дрон"));
    }

    #[test]
    fn starts_with_free_drone_then_recommends_suction() {
        let materials = materials();
        let mut campaign = CampaignProgress::default();
        let drone = research_objective_for(&campaign, &materials, None, false, |_| 0).unwrap();
        assert!(drone.title.contains("Дрон"));
        assert_eq!(drone.resource, "Бесплатно");
        assert!(drone.detail.contains("[E]"));
        assert_eq!(drone.progress, 1.0);
        assert!(!drone.effect.is_empty());

        campaign.research.drone = 1;
        let suction = research_objective_for(&campaign, &materials, None, false, |_| 0).unwrap();
        assert!(suction.title.contains("Сбор"));
        assert_eq!(suction.resource, "Regolith sand · 0/101 ед. · 1 ед. на анализ");
    }

    #[test]
    fn analyzing_the_separate_sample_reveals_purchase_action() {
        let materials = materials();
        let mut campaign = CampaignProgress::default();
        campaign.research.drone = 1;
        let regolith = materials.id("regolith").unwrap();
        let analyze = research_objective_for(&campaign, &materials, None, true, |id| {
            assert_eq!(id, regolith);
            100
        }).unwrap();
        assert!(analyze.detail.contains("Анализ 1 ед."));
        assert!(analyze.progress < 1.0);

        campaign.research.analyzed.push("regolith".into());
        let collect = research_objective_for(&campaign, &materials, None, false, |_| 99).unwrap();
        assert!(collect.detail.contains("Соберите материал"));
        assert_eq!(collect.resource, "Regolith sand · 99/100 ед.");
        let study = research_objective_for(&campaign, &materials, None, true, |_| 100).unwrap();
        assert!(study.detail.contains("Нажмите «Изучить»"));
        assert_eq!(study.progress, 1.0);
    }

    #[test]
    fn first_levels_precede_upgrades_and_completed_projects_disappear() {
        let materials = materials();
        let mut campaign = CampaignProgress::default();
        campaign.research.drone = 1;
        campaign.research.suction = 1;
        for kind in vi_machines::BUILDING_ORDER {
            let objective = research_objective_for(&campaign, &materials, None, false, |_| 0).unwrap();
            assert_eq!(objective.title, format!("Изучить «{}» · ур. 1", building_name(kind)));
            campaign.grant(Reward::Building(kind));
        }
        let storage = research_objective_for(&campaign, &materials, None, false, |_| 0).unwrap();
        assert!(storage.title.contains("Инвентарь"));
        campaign.research.storage = 1;
        let drill = research_objective_for(&campaign, &materials, None, false, |_| 0).unwrap();
        assert!(drill.title.contains("Бур"));
        campaign.research.drill = 1;
        let upgrade = research_objective_for(&campaign, &materials, None, false, |_| 0).unwrap();
        assert!(upgrade.title.starts_with("Улучшить"));

        campaign.grant_all_upgrades_and_buildings();
        campaign.research.storage = 4;
        campaign.research.drill = 4;
        campaign.research.suction = 4;
        assert!(research_objective_for(&campaign, &materials, None, false, |_| 0).is_none());
    }
}
