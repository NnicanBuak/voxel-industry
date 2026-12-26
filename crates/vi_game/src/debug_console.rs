//! Text chat and supported world-rule commands in every build; developer commands only in debug builds.
use std::collections::VecDeque;

#[cfg(any(debug_assertions, test))]
use glam::Vec3;
#[cfg(any(debug_assertions, test))]
use serde::{Deserialize, Serialize};
#[cfg(any(debug_assertions, test))]
use vi_machines::research::ResearchProject;
#[cfg(any(debug_assertions, test))]
use vi_machines::{BUILDING_ORDER, MachineKind, MachineSystem, Placement, Reward};
#[cfg(any(debug_assertions, test))]
use vi_world::VoxelWorld;

use crate::game::Game;
#[cfg(any(debug_assertions, test))]
use crate::tools::InventoryAction;

#[cfg(any(debug_assertions, test))]
const UPGRADES: [(&str, Reward); 9] = [
    ("shovel", Reward::Shovel),
    ("pickaxe", Reward::Pickaxe),
    ("vacuum", Reward::Vacuum),
    ("drill", Reward::Drill),
    ("backpack", Reward::Backpack),
    ("dynamite", Reward::Dynamite),
    ("jetpack", Reward::Jetpack),
    ("light_cube", Reward::LightCube),
    ("drill_vacuum", Reward::DrillVacuum),
];
#[cfg(any(debug_assertions, test))]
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
#[cfg(any(debug_assertions, test))]
const DRONE: [(&str, ResearchProject); 4] = [
    ("drone", ResearchProject::Drone),
    ("drone_suction", ResearchProject::DroneSuction),
    ("drone_storage", ResearchProject::DroneStorage),
    ("drone_drill", ResearchProject::DroneDrill),
];

/// The only player-control actions allowed on the debug-only host wire.
#[cfg(any(debug_assertions, test))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PlayerControl {
    ToggleFly,
    Teleport(Vec3),
    TeleportNear { feet: Vec3, heading: Vec3 },
}

#[cfg(any(debug_assertions, test))]
#[derive(Debug, PartialEq, Eq)]
enum PlayerCommand {
    Players,
    Fly(Option<String>),
    GrantAll(Option<String>),
    TeleportSelfToPlayer(String),
    TeleportPlayerToPlayer(String, String),
    TeleportCoordinates(Option<String>, [String; 3]),
}

/// Preserve nickname case and quoted spaces. Only these explicitly recognized
/// player commands use this tokenizer; the older diagnostic grammar is unchanged.
#[cfg(any(debug_assertions, test))]
fn player_command(input: &str) -> Result<Option<PlayerCommand>, &'static str> {
    let input = input.trim().trim_start_matches('/');
    let verb = input.split_whitespace().next().unwrap_or_default().to_ascii_lowercase();
    if !matches!(verb.as_str(), "players" | "fly" | "grant" | "tp") { return Ok(None); }
    let mut words = Vec::new();
    let mut word = String::new();
    let mut started = false;
    let mut quoted = false;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => { quoted = !quoted; started = true; }
            '\\' if quoted && matches!(chars.peek().copied(), Some('"' | '\\')) => {
                word.push(chars.next().unwrap()); started = true;
            }
            ch if ch.is_whitespace() && !quoted => {
                if started { words.push(std::mem::take(&mut word)); started = false; }
            }
            ch => { word.push(ch); started = true; }
        }
    }
    if quoted { return Err("Закройте кавычки в имени игрока"); }
    if started { words.push(word); }
    let args = &words[1..];
    let command = match (verb.as_str(), args) {
        ("players", []) => PlayerCommand::Players,
        ("fly", []) => PlayerCommand::Fly(None),
        ("fly", [name]) => PlayerCommand::Fly(Some(name.clone())),
        ("grant", [all]) if all.eq_ignore_ascii_case("all") => PlayerCommand::GrantAll(None),
        ("grant", [all, name]) if all.eq_ignore_ascii_case("all") && !name.trim().is_empty() => {
            PlayerCommand::GrantAll(Some(name.clone()))
        }
        ("tp", [name]) => PlayerCommand::TeleportSelfToPlayer(name.clone()),
        ("tp", [source, target]) => PlayerCommand::TeleportPlayerToPlayer(source.clone(), target.clone()),
        ("tp", [x, y, z]) => PlayerCommand::TeleportCoordinates(None, [x.clone(), y.clone(), z.clone()]),
        ("tp", [name, x, y, z]) => PlayerCommand::TeleportCoordinates(Some(name.clone()), [x.clone(), y.clone(), z.clone()]),
        ("players", _) => return Err("Использование: /players"),
        ("fly", _) => return Err("Использование: /fly [игрок]"),
        ("grant", _) => return Err("Использование: /grant all [игрок]"),
        _ => return Err("Использование: /tp <игрок> | <игрок> <игрок> | [игрок] <x> <y> <z>"),
    };
    Ok(Some(command))
}

#[cfg(any(debug_assertions, test))]
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum WorldCommand {
    Upgrade(Option<Reward>),
    Research(Option<ResearchProject>),
    Spawn(MachineKind, Vec3),
    SpawnLight(Vec3),
}

#[cfg(any(debug_assertions, test))]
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

#[cfg(any(debug_assertions, test))]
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
    #[cfg(any(debug_assertions, test))]
    Recordings,
}

#[derive(Debug, PartialEq, Eq)]
enum ChatInput<'a> {
    Empty,
    Text(&'a str),
    WorldRule(&'a str),
    ReleaseHelp,
    DebugCommand(&'a str),
    CommandsUnavailable,
}

/// Only an explicit slash starts a command; text that happens to say "help"
/// is an ordinary chat message. Received network text never goes through this.
fn classify_input(input: &str, debug_build: bool) -> ChatInput<'_> {
    let input = input.trim();
    if input.is_empty() { ChatInput::Empty }
    else if input.starts_with("//") { ChatInput::Text(&input[1..]) }
    else if input.starts_with('/') {
        let verb = input.split_whitespace().next().unwrap_or_default();
        if verb.eq_ignore_ascii_case("/gamerule") { ChatInput::WorldRule(input) }
        else if debug_build { ChatInput::DebugCommand(input) }
        else if input.eq_ignore_ascii_case("/help") { ChatInput::ReleaseHelp }
        else { ChatInput::CommandsUnavailable }
    } else { ChatInput::Text(input) }
}

pub(crate) const MAX_CHAT_CHARS: usize = 256;
pub(crate) const MAX_CHAT_BYTES: usize = MAX_CHAT_CHARS * 4;

pub(crate) fn chat_character(ch: char) -> bool {
    !ch.is_control() && !matches!(ch, '\u{061c}' | '\u{200e}' | '\u{200f}'
        | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{206f}')
}

pub(crate) fn valid_chat_text(text: &str) -> bool {
    !text.is_empty() && text == text.trim() && text.len() <= MAX_CHAT_BYTES
        && text.chars().count() <= MAX_CHAT_CHARS && text.chars().all(chat_character)
}

impl Console {
    pub fn cancel(&mut self) {
        self.open = false;
        self.input.clear();
        self.draft.clear();
        self.history_index = None;
    }

    /// New multiplayer sessions must not mix unrelated chat histories.
    pub fn reset_session(&mut self) {
        self.cancel();
        self.history.clear();
        self.output.clear();
    }

    pub fn receive(&mut self, game: &mut Game) {
        for (nickname, message) in game.drain_chat() {
            // Plain text, with the authenticated nickname already resolved by
            // the game session. Never interpret received slash commands.
            self.say(format!("{nickname}: {message}"));
        }
        #[cfg(any(debug_assertions, test))]
        for message in game.tools.debug_results.drain(..) {
            self.say(message);
        }
    }

    pub fn draw(&mut self, ctx: &egui::Context, game: &mut Game) -> Option<LocalCommand> {
        self.receive(game);
        if !self.open && !game.menu_open() {
            egui::Area::new(egui::Id::new("chat_hint"))
                .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(12.0, -12.0))
                .interactable(false).show(ctx, |ui| { ui.small("Enter — чат / команды"); });
        }
        if !self.open && self.output.back().is_none_or(|(_, time)| time.elapsed().as_secs_f32() >= 10.0) {
            return None;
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
        egui::Area::new(egui::Id::new("chat_input"))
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
                    .char_limit(MAX_CHAT_CHARS)
                    .hint_text("Сообщение или /help"),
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
                next = self.submit_input(&input, game);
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

    fn submit_input(&mut self, input: &str, game: &mut Game) -> Option<LocalCommand> {
        let input = input.trim();
        if !input.is_empty() && !valid_chat_text(input) {
            self.say("Введите 1–256 видимых символов в одной строке");
            return None;
        }
        match classify_input(input, cfg!(debug_assertions)) {
            ChatInput::Empty => {}
            ChatInput::Text(text) => {
                if !valid_chat_text(text) {
                    self.say("Сообщение должно содержать 1–256 видимых символов в одной строке");
                } else if game.is_multiplayer() {
                    if let Err(error) = game.send_chat(text) { self.say(error.to_string()); }
                    else { self.receive(game); }
                } else {
                    self.say(format!("Вы: {text}"));
                }
            }
            ChatInput::WorldRule(command) => {
                self.say(format!("> {command}"));
                self.say(game.world_rule_command(command).unwrap_or_else(|| "Использование: /gamerule".into()));
            }
            ChatInput::ReleaseHelp => {
                for line in [
                    "/gamerule — доступные правила мира",
                    "/gamerule <правило> — значение",
                    "/gamerule <правило> <значение> — изменить (создатель сетевого мира)",
                    "// — отправить сообщение, начинающееся с /",
                ] { self.say(line); }
            }
            ChatInput::CommandsUnavailable => self.say("Команда недоступна. /help — доступные команды"),
            ChatInput::DebugCommand(command) => {
                #[cfg(debug_assertions)]
                {
                    self.say(format!("> {command}"));
                    match self.run_command(command, game) {
                        Ok(action) => return action,
                        Err(message) => self.say(message),
                    }
                }
                #[cfg(not(debug_assertions))]
                {
                    let _ = command;
                    self.say("Команды доступны только в debug-сборке");
                }
            }
        }
        None
    }

    #[cfg(any(debug_assertions, test))]
    fn run_command(&mut self, input: &str, game: &mut Game) -> Result<Option<LocalCommand>, &'static str> {
        if let Some(command) = player_command(input)? {
            match command {
                PlayerCommand::Players => {
                    for line in game.debug_players() { self.say(line); }
                }
                PlayerCommand::Fly(name) => {
                    let actor = name.as_deref().map(|name| game.debug_resolve_player(name)).transpose()?;
                    self.say(game.debug_player_control(actor, PlayerControl::ToggleFly)?);
                }
                PlayerCommand::GrantAll(name) => {
                    let target = name.as_deref().map(|name| game.debug_resolve_player(name)).transpose()?;
                    if game.is_multiplayer() {
                        game.queue_inventory_action(InventoryAction::GrantAll { target });
                        self.say("Улучшения и исследования общие для всего мира.");
                    } else {
                        game.debug_grant_all_upgrades_and_buildings();
                    }
                }
                PlayerCommand::TeleportSelfToPlayer(name) => {
                    let actor = game.debug_resolve_player(&name)?;
                    if game.debug_is_local_actor(actor) { return Err("Вы уже у этого игрока"); }
                    let (feet, heading) = game.debug_player_pose(actor)?;
                    self.say(game.debug_player_control(None, PlayerControl::TeleportNear { feet, heading })?);
                }
                PlayerCommand::TeleportPlayerToPlayer(source, target) => {
                    let source = game.debug_resolve_player(&source)?;
                    let target = game.debug_resolve_player(&target)?;
                    if source == target { return Err("Укажите двух разных игроков"); }
                    let (feet, heading) = game.debug_player_pose(target)?;
                    self.say(game.debug_player_control(Some(source), PlayerControl::TeleportNear { feet, heading })?);
                }
                PlayerCommand::TeleportCoordinates(name, values) => {
                    let actor = name.as_deref().map(|name| game.debug_resolve_player(name)).transpose()?;
                    let base = if values.iter().any(|v| v.starts_with('~')) {
                        match actor {
                            Some(actor) => game.debug_player_pose(actor)?.0,
                            None => game.player.feet,
                        }
                    } else { Vec3::ZERO };
                    let feet = coordinates_at([&values[0], &values[1], &values[2]], base)?;
                    self.say(game.debug_player_control(actor, PlayerControl::Teleport(feet))?);
                }
            }
            return Ok(None);
        }
        let input = input.trim().trim_start_matches('/').to_ascii_lowercase();
        let args: Vec<_> = input.split_whitespace().collect();
        // Mutating debug simulation commands are single-player test aids. Sending
        // their debug-only InventoryAction variant would be invalid for release peers.
        if game.is_multiplayer() && !matches!(args.first().copied(), Some("help" | "list" | "pos" | "puppet")) {
            return Err("Эта команда недоступна в сетевой игре");
        }
        let command = match args.as_slice() {
            ["help"] => {
                for line in [
                    "/gamerule [имя] [значение] — настройки мира",
                    "/upgrade <id|all>  ·  /research <id|all>",
                    "/spawn <building|light_cube> <x> <y> <z>  ·  /pos  ·  /list",
                    "/players  ·  /fly [игрок]  ·  /tp <игрок>",
                    "/tp [игрок] <x> <y> <z>  ·  /tp <игрок> <игрок>",
                    "/fly и /tp для других игроков доступны хосту. Команды доступны в debug-сборках.",
                    "Имена с пробелами — в кавычках; /players показывает #номер. Координаты ~ — относительно игрока.",
                    "/grant all (весь мир)  ·  /launch  ·  /ship  ·  /recordings",
                    "/puppet — сетевой манекен, RTT 90 мс (debug)",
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
            ["launch"] => {
                game.debug_send_rocket();
                return Ok(None);
            }
            ["ship"] => {
                game.debug_ship_mass(0.05);
                return Ok(None);
            }
            ["puppet"] => {
                let active = game.toggle_debug_puppet()?;
                self.say(if active { "Манекен включён: RTT 90 мс (45 мс в одну сторону), только визуальная реплика" } else { "Манекен выключен" });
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

#[cfg(any(debug_assertions, test))]
fn lookup<T: Copy>(items: &[(&str, T)], name: &str) -> Option<T> {
    items
        .iter()
        .find(|(id, _)| *id == name)
        .map(|(_, item)| *item)
}

#[cfg(any(debug_assertions, test))]
fn names<T>(items: &[(&str, T)]) -> String {
    items
        .iter()
        .map(|(name, _)| *name)
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(any(debug_assertions, test))]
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
    fn player_commands_preserve_quoted_names_and_all_teleport_forms() {
        assert_eq!(player_command("/PLAYERS"), Ok(Some(PlayerCommand::Players)));
        assert_eq!(player_command("/fly"), Ok(Some(PlayerCommand::Fly(None))));
        assert_eq!(player_command("/fly \"Новый Игрок\""), Ok(Some(PlayerCommand::Fly(Some("Новый Игрок".into())))));
        assert_eq!(player_command("/tp \"Alpha Base\""), Ok(Some(PlayerCommand::TeleportSelfToPlayer("Alpha Base".into()))));
        assert_eq!(player_command("/tp #2 \"Alpha Base\""), Ok(Some(PlayerCommand::TeleportPlayerToPlayer("#2".into(), "Alpha Base".into()))));
        assert_eq!(player_command("/tp 1 ~2 3"), Ok(Some(PlayerCommand::TeleportCoordinates(None, ["1".into(), "~2".into(), "3".into()]))));
        assert_eq!(player_command("/tp \"Alpha Base\" 1 2 3"), Ok(Some(PlayerCommand::TeleportCoordinates(Some("Alpha Base".into()), ["1".into(), "2".into(), "3".into()]))));
        assert!(player_command("/tp \"unfinished").is_err());
        assert!(player_command("/players more").is_err());
        assert_eq!(player_command("/research all"), Ok(None));
    }

    #[test]
    fn grant_all_accepts_self_or_one_player() {
        assert_eq!(player_command("/grant all"), Ok(Some(PlayerCommand::GrantAll(None))));
        assert_eq!(player_command("/GRANT ALL \"Новый Игрок\""), Ok(Some(PlayerCommand::GrantAll(Some("Новый Игрок".into())))));
        assert_eq!(player_command("/grant all #2"), Ok(Some(PlayerCommand::GrantAll(Some("#2".into())))));
        assert!(player_command("/grant all One Two").is_err());
        assert!(player_command("/grant all \"\"").is_err());
        assert!(player_command("/grant").is_err());
    }

    #[test]
    fn plain_text_world_rules_and_debug_commands_are_distinct() {
        for debug in [false, true] {
            assert_eq!(classify_input("  Hello   world!  ", debug), ChatInput::Text("Hello   world!"));
            assert_eq!(classify_input("help", debug), ChatInput::Text("help"));
            assert_eq!(classify_input("  ", debug), ChatInput::Empty);
        }
        assert_eq!(classify_input("/help", false), ChatInput::ReleaseHelp);
        assert_eq!(classify_input("/UPGRADE all", false), ChatInput::CommandsUnavailable);
        assert_eq!(classify_input(" /help ", true), ChatInput::DebugCommand("/help"));
        for debug in [false, true] {
            assert_eq!(classify_input("/GAMERULE dayLength 90", debug), ChatInput::WorldRule("/GAMERULE dayLength 90"));
            assert_eq!(classify_input("//grant all", debug), ChatInput::Text("/grant all"));
            assert!(valid_chat_text("Привет!"));
            assert!(!valid_chat_text("a\nb"));
            assert!(!valid_chat_text("a\u{202e}b"));
        }
    }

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
