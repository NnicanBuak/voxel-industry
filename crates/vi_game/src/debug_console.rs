//! Command entry for gameplay diagnostics in debug builds.
use std::collections::VecDeque;

use glam::Vec3;
use serde::{Deserialize, Serialize};
use vi_machines::research::ResearchProject;
use vi_machines::{BUILDING_ORDER, MachineKind, MachineSystem, Placement, Reward};
use vi_world::VoxelWorld;

use crate::game::Game;
use crate::tools::InventoryAction;

const UPGRADES: [(&str, Reward); 8] = [
    ("shovel", Reward::Shovel),
    ("pickaxe", Reward::Pickaxe),
    ("vacuum", Reward::Vacuum),
    ("drill", Reward::Drill),
    ("backpack", Reward::Backpack),
    ("dynamite", Reward::Dynamite),
    ("jetpack", Reward::Jetpack),
    ("light_cube", Reward::LightCube),
];
const BUILDINGS: [(&str, MachineKind); 9] = [
    ("platform", MachineKind::Platform),
    ("drill", MachineKind::Drill),
    ("container", MachineKind::Container),
    ("compressor", MachineKind::Compressor),
    ("excavator", MachineKind::Excavator),
    ("mini_excavator", MachineKind::MiniExcavator),
    ("tunnel_drill", MachineKind::TunnelDrill),
    ("crusher", MachineKind::Crusher),
    ("collector", MachineKind::Collector),
];
const DRONE: [(&str, ResearchProject); 4] = [
    ("drone", ResearchProject::Drone),
    ("drone_suction", ResearchProject::DroneSuction),
    ("drone_storage", ResearchProject::DroneStorage),
    ("drone_drill", ResearchProject::DroneDrill),
];

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum WorldCommand {
    Upgrade(Option<Reward>),
    Research(Option<ResearchProject>),
    Spawn(MachineKind, Vec3),
    SpawnLight(Vec3),
}

impl WorldCommand {
    pub(crate) fn apply(self, machines: &mut MachineSystem, world: &mut VoxelWorld) -> String {
        if let Self::Spawn(kind, origin) = self {
            if !origin.is_finite()
                || origin.cmplt(Vec3::ZERO).any()
                || origin.cmpge(Vec3::splat(world.size_voxels() as f32)).any()
            {
                return "Координаты за пределами мира".into();
            }
            let placement = Placement::new(
                kind,
                origin,
                spawn_rotation(world.up_at(origin)),
            );
            return match machines.place(world, placement) {
                Ok(id) => format!("Постройка №{id} создана в {origin:.2}"),
                Err(error) => format!("Не удалось разместить постройку ({error:?})"),
            };
        }
        let mut campaign = machines.campaign().clone();
        match self {
            Self::Upgrade(Some(reward)) => campaign.grant(reward),
            Self::Upgrade(None) => {
                for (_, reward) in UPGRADES {
                    for _ in 0..4 {
                        campaign.grant(reward);
                    }
                }
            }
            Self::Research(Some(ResearchProject::Building(kind))) => {
                campaign.grant(Reward::Building(kind));
            }
            Self::Research(Some(project)) => {
                campaign.research.drone = 1;
                let next = |level: u8| level.saturating_add(1).min(4);
                match project {
                    ResearchProject::DroneSuction => {
                        campaign.research.suction = next(campaign.research.suction)
                    }
                    ResearchProject::DroneStorage => {
                        campaign.research.storage = next(campaign.research.storage)
                    }
                    ResearchProject::DroneDrill => {
                        campaign.research.suction = campaign.research.suction.max(1);
                        campaign.research.drill = next(campaign.research.drill);
                    }
                    _ => {}
                }
            }
            Self::Research(None) => {
                for kind in BUILDING_ORDER {
                    for _ in 0..4 {
                        campaign.grant(Reward::Building(kind));
                    }
                }
                campaign.research.drone = 1;
                campaign.research.suction = 4;
                campaign.research.storage = 4;
                campaign.research.drill = 4;
            }
            Self::Spawn(..) | Self::SpawnLight(..) => unreachable!(),
        }
        machines.set_campaign(campaign);
        "Прогресс обновлён".into()
    }
}

fn spawn_rotation(up: Vec3) -> glam::Quat {
    let forward = if up.dot(Vec3::Z).abs() > 0.99 { Vec3::X } else { Vec3::Z };
    vi_machines::basis_rotation(up, forward)
}

#[derive(Default)]
pub(crate) struct Console {
    pub open: bool,
    input: String,
    history: VecDeque<String>,
    history_index: Option<usize>,
    draft: String,
    output: VecDeque<(String, std::time::Instant)>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum LocalCommand {
    Recordings,
}

impl Console {
    pub fn cancel(&mut self) {
        self.open = false;
        self.input.clear();
        self.draft.clear();
        self.history_index = None;
    }

    pub fn draw(&mut self, ctx: &egui::Context, game: &mut Game) -> Option<LocalCommand> {
        for message in game.tools.debug_results.drain(..) {
            self.say(message);
        }
        let mut next = None;
        let width = (ctx.content_rect().width() - 24.0).max(100.0);
        let history_width = width.min(620.0);
        egui::Area::new(egui::Id::new("chat_history"))
            .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(12.0, -72.0))
            .order(egui::Order::Foreground).movable(false)
            .interactable(self.open)
            .show(ctx, |ui| {
                ui.set_width(history_width);
                egui::ScrollArea::vertical().max_height(240.0).stick_to_bottom(true).show(ui, |ui| {
                    for (line, time) in &self.output {
                        let age = time.elapsed().as_secs_f32();
                        let opacity = if self.open { 1.0 } else { (10.0 - age).clamp(0.0, 1.0) };
                        if opacity <= 0.0 { continue; }
                        egui::Frame::new().fill(egui::Color32::from_black_alpha((150.0 * opacity) as u8))
                            .show(ui, |ui| { ui.label(egui::RichText::new(line).monospace()
                                .color(egui::Color32::from_white_alpha((255.0 * opacity) as u8))); });
                    }
                });
            });
        if !self.open {
            if self.output.back().is_some_and(|(_, time)| time.elapsed().as_secs_f32() < 10.0) {
                ctx.request_repaint_after(std::time::Duration::from_millis(100));
            }
            return None;
        }
        egui::Area::new(egui::Id::new("debug_chat_input"))
            .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(12.0, -12.0))
            .order(egui::Order::Foreground).movable(false)
            .show(ctx, |ui| {
            ui.set_width(width);
            let (up, down, enter) = ui.input_mut(|input| {
                (
                    input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp),
                    input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowDown),
                    input.consume_key(egui::Modifiers::NONE, egui::Key::Enter),
                )
            });
            if up && !self.history.is_empty() {
                if self.history_index.is_none() {
                    self.draft.clone_from(&self.input);
                }
                let index = self
                    .history_index
                    .unwrap_or(self.history.len())
                    .saturating_sub(1);
                self.history_index = Some(index);
                self.input.clone_from(&self.history[index]);
            }
            if down {
                if let Some(index) = self.history_index {
                    self.history_index = (index + 1 < self.history.len()).then_some(index + 1);
                    self.input
                        .clone_from(self.history_index.map_or(&self.draft, |i| &self.history[i]));
                }
            }
            let field = ui.add(
                egui::TextEdit::singleline(&mut self.input)
                    .font(egui::TextStyle::Monospace)
                    .desired_width(f32::INFINITY)
                    .background_color(egui::Color32::from_black_alpha(190))
                    .char_limit(256)
                    .hint_text("/help"),
            );
            field.request_focus();
            if enter {
                self.open = false;
                if self.input.trim().is_empty() { self.input.clear(); return; }
                let input = std::mem::take(&mut self.input);
                self.history_index = None;
                if self.history.len() == 64 {
                    self.history.pop_front();
                }
                self.history.push_back(input.clone());
                self.say(format!("> {input}"));
                match self.run(&input, game) {
                    Ok(action) => next = action,
                    Err(message) => self.say(message),
                }
            }
        });
        next
    }

    fn say(&mut self, message: impl Into<String>) {
        if self.output.len() == 128 {
            self.output.pop_front();
        }
        self.output.push_back((message.into(), std::time::Instant::now()));
    }

    fn run(&mut self, input: &str, game: &mut Game) -> Result<Option<LocalCommand>, &'static str> {
        let input = input.trim().trim_start_matches('/').to_ascii_lowercase();
        let args: Vec<_> = input.split_whitespace().collect();
        let command = match args.as_slice() {
            ["help"] => {
                for line in [
                    "/upgrade <id|all>  ·  /research <id|all>",
                    "/spawn <building|light_cube> <x> <y> <z>  ·  /pos  ·  /list",
                    "Координаты с ~ задаются относительно игрока",
                    "/fly  ·  /grant all  ·  /launch  ·  /ship  ·  /recordings",
                ] {
                    self.say(line);
                }
                return Ok(None);
            }
            ["list"] => {
                self.say(format!("Снаряжение: {}", names(&UPGRADES)));
                self.say(format!("Постройки: {}", names(&BUILDINGS)));
                self.say(format!("Исследования: постройки, {}", names(&DRONE)));
                return Ok(None);
            }
            ["pos"] => {
                self.say(format!(
                    "Позиция в мировых вокселях: {:.2}",
                    game.player.feet
                ));
                return Ok(None);
            }
            ["fly"] => {
                game.player.noclip = !game.player.noclip;
                self.say(if game.player.noclip {
                    "Полёт включён"
                } else {
                    "Полёт выключен"
                });
                return Ok(None);
            }
            ["grant", "all"] => {
                game.debug_grant_all_upgrades_and_buildings();
                return Ok(None);
            }
            ["launch"] => {
                game.debug_send_rocket();
                return Ok(None);
            }
            ["ship"] => {
                game.debug_ship_mass(0.05);
                return Ok(None);
            }
            ["recordings"] => return Ok(Some(LocalCommand::Recordings)),
            ["upgrade", "all"] => WorldCommand::Upgrade(None),
            ["upgrade", id] => WorldCommand::Upgrade(Some(
                lookup(&UPGRADES, id).ok_or("Неизвестный апгрейд. См. /list")?,
            )),
            ["research", "all"] => WorldCommand::Research(None),
            ["research", id] => WorldCommand::Research(Some(
                lookup(&DRONE, id)
                    .or_else(|| lookup(&BUILDINGS, id).map(ResearchProject::Building))
                    .ok_or("Неизвестное исследование. См. /list")?,
            )),
            ["spawn", "light_cube", x, y, z] => WorldCommand::SpawnLight(
                coordinates_at([x, y, z], game.player.feet)?,
            ),
            ["spawn", id, x, y, z] => WorldCommand::Spawn(
                lookup(&BUILDINGS, id).ok_or("Неизвестная постройка. См. /list")?,
                coordinates_at([x, y, z], game.player.feet)?,
            ),
            _ => return Err("Неизвестная команда или неверные аргументы. См. /help"),
        };
        game.queue_inventory_action(InventoryAction::Debug(command));
        self.say("Команда поставлена в очередь симуляции");
        Ok(None)
    }
}

fn lookup<T: Copy>(items: &[(&str, T)], name: &str) -> Option<T> {
    items
        .iter()
        .find(|(id, _)| *id == name)
        .map(|(_, item)| *item)
}

fn names<T>(items: &[(&str, T)]) -> String {
    items
        .iter()
        .map(|(name, _)| *name)
        .collect::<Vec<_>>()
        .join(", ")
}

fn coordinates_at(values: [&str; 3], base: Vec3) -> Result<Vec3, &'static str> {
    let parse = |value: &str, origin: f32| -> Result<f32, &'static str> {
        let (relative, number) = match value.strip_prefix('~') {
            Some(rest) => (true, rest),
            None => (false, value),
        };
        let number = if relative && number.is_empty() { 0.0 } else {
            number.parse::<f32>().map_err(|_| "Ожидались координаты в мировых вокселях")?
        };
        let result = if relative { origin + number } else { number };
        if result.is_finite() { Ok(result) } else { Err("Ожидались конечные координаты") }
    };
    Ok(Vec3::new(parse(values[0], base.x)?, parse(values[1], base.y)?, parse(values[2], base.z)?))
}

#[cfg(test)]
fn coordinates([x, y, z]: [&str; 3]) -> Result<Vec3, &'static str> {
    let parse = |value: &str| {
        value
            .parse::<f32>()
            .ok()
            .filter(|n| n.is_finite())
            .ok_or("Ожидались три конечных числа в мировых вокселях")
    };
    Ok(Vec3::new(parse(x)?, parse(y)?, parse(z)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_rotation_is_finite_at_poles() {
        for up in [Vec3::Z, -Vec3::Z, Vec3::Y] {
            assert!(spawn_rotation(up).is_finite());
        }
    }

    #[test]
    fn relative_coordinates_resolve_against_player_position() {
        assert_eq!(
            coordinates_at(["~", "~2.5", "-3"], Vec3::new(10.0, 20.0, 30.0)),
            Ok(Vec3::new(10.0, 22.5, -3.0)),
        );
        assert!(coordinates_at(["~nan", "0", "0"], Vec3::ZERO).is_err());
    }

    #[test]
    fn coordinates_require_finite_numbers() {
        assert_eq!(
            coordinates(["2", "-3.5", "10"]),
            Ok(Vec3::new(2.0, -3.5, 10.0))
        );
        assert!(coordinates(["nan", "0", "0"]).is_err());
        assert!(coordinates(["0", "1e90", "0"]).is_err());
    }
}
