//! Main menu and explicit save selection. Creating a preview never writes a save.
use crate::save::{self, SaveEntry};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use vi_core::config::{WorldConfig, WorldRules, PhysicsConfig};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Screen {
    Main,
    Saves,
    New,
    Multiplayer,
    WorldRules,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LobbyShaders {
    Unknown,
    Preparing,
    Ready,
    Failed,
}

pub struct LobbyMember {
    pub id: String,
    pub name: String,
    pub ready: bool,
    pub shaders: LobbyShaders,
}

pub struct LobbyView {
    pub code: String,
    pub lobby_id: String,
    pub running: bool,
    pub local_id: String,
    pub owner_id: String,
    pub save_name: Option<String>,
    /// Confirmed local save path, available to the owner only; names need not be unique.
    pub selected_save_path: Option<PathBuf>,
    pub save_verified: bool,
    pub members: Vec<LobbyMember>,
}

const LOBBY_CODE_LEN: usize = 6;
const RECONNECT_FILE: &str = "last-lobby.json";
const RECONNECT_PROBE_INTERVAL: Duration = Duration::from_secs(10);
const RECONNECT_CONFIRMATION_TTL: Duration = Duration::from_secs(15);

/// Local, non-secret pointer, never evidence that a session still exists.
/// The EOS lobby ID is immutable; the short code alone is not unique over time.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ReconnectTicket {
    pub code: String,
    pub lobby_id: String,
    pub owner_id: String,
}

impl ReconnectTicket {
    pub(crate) fn valid(&self) -> bool {
        self.code.len() == LOBBY_CODE_LEN && self.code.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
            && (1..=128).contains(&self.lobby_id.len())
            && self.lobby_id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            && self.owner_id.len() == 32 && self.owner_id.bytes().all(|b| b.is_ascii_hexdigit())
    }

    fn read(root: &Path) -> Option<Self> {
        use std::io::Read;
        let file = std::fs::File::open(root.join(RECONNECT_FILE)).ok()?;
        let mut bytes = Vec::new();
        file.take(1025).read_to_end(&mut bytes).ok()?;
        if bytes.len() > 1024 { return None; }
        let ticket: Self = serde_json::from_slice(&bytes).ok()?;
        ticket.valid().then_some(ticket)
    }

    fn write(&self, root: &Path) -> anyhow::Result<()> {
        use std::io::Write;
        anyhow::ensure!(self.valid(), "Invalid reconnect ticket");
        std::fs::create_dir_all(root)?;
        let tmp = root.join("last-lobby.json.tmp");
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(&serde_json::to_vec(self)?)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(tmp, root.join(RECONNECT_FILE))?;
        Ok(())
    }
}

pub(crate) fn normalize_lobby_name(name: &str) -> String {
    name.chars()
        .filter(|ch| crate::debug_console::chat_character(*ch))
        .collect::<String>()
        .trim()
        .chars()
        .take(24)
        .collect::<String>()
        .trim_end()
        .to_owned()
}

fn filter_lobby_code(code: &str) -> String {
    code.chars()
        .filter(char::is_ascii_alphanumeric)
        .take(LOBBY_CODE_LEN)
        .map(|symbol| symbol.to_ascii_uppercase())
        .collect()
}

pub enum Action {
    Resume,
    Settings,
    Exit,
    Load(SaveEntry),
    ChangeWorldRules(WorldRules),
    Delete { root: PathBuf, entry: SaveEntry },
    Create { name: String, config: WorldConfig },
    CreateLobby(String),
    JoinLobby(String, String),
    ProbeReconnect(ReconnectTicket),
    ReconnectLobby(ReconnectTicket, String),
    ReturnToLobby,
    ResumeLobbyFromCheckpoint { path: PathBuf, name: String },
    SetLobbyName(String),
    SendLobbyChat { lobby_id: String, text: String },
    LeaveLobby,
    ToggleLobbyReady(bool),
    KickLobbyMember(String),
    SelectLobbySave(SaveEntry, Option<WorldRules>, Option<bool>),
    SelectLobbyNewWorld(WorldRules, bool),
    StartLobbyGame,
}
pub(crate) struct ShaderWarmup {
    progress: std::sync::Arc<vi_render::PrecompileProgress>,
}

fn shader_details_max_height(screen_height: f32, header_height: f32) -> f32 {
    (screen_height - header_height - 40.0).max(0.0)
}

impl ShaderWarmup {
    pub fn new(progress: std::sync::Arc<vi_render::PrecompileProgress>) -> Self {
        Self { progress }
    }

    /// Retain the report for diagnostics, even after the worker finishes.
    pub fn progress(&self) -> Option<(u32, u32)> { Some(self.progress.counts()) }

    pub fn is_running(&self) -> bool { !self.progress.is_finished() }

    pub fn details(&self) -> vi_render::PrecompileDetails { self.progress.details() }

    pub fn draw(ctx: &egui::Context, (done, total): (u32, u32), details: &vi_render::PrecompileDetails, running: bool) {
        if !running && details.error.is_none() { return; }
        use vi_render::{DriverCacheState as Cache, PipelinePreparation as Prep};
        let cache_reason = |offered: bool| -> &str {
            if !offered { return "Пайплайн запрошен без дискового кэша"; }
            match &details.cache {
                Cache::Loaded { .. } => "Кэш передан драйверу; попадание или компиляция не раскрываются",
                Cache::Cold(_) => "При запуске файл кэша отсутствовал; возможен кэш текущего запуска",
                Cache::ReadFailed { .. } => "Дисковый кэш не прочитан; создан новый",
                Cache::Rejected { .. } => "Старый кэш отклонён wgpu; создан новый",
                _ => "Кэш передан драйверу; результат неизвестен",
            }
        };
        egui::Area::new(egui::Id::new("shader_warmup"))
            .anchor(egui::Align2::RIGHT_BOTTOM, [-16.0, -16.0])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    let details_id = ui.make_persistent_id(egui::IdSalt::new("shader_diagnostics_header"));
                    let expanded = egui::collapsing_header::CollapsingState::load_with_default_open(ctx, details_id, false).is_open();
                    let width = if expanded { 560.0 } else { 360.0 };
                    ui.set_width((ctx.content_rect().width() - 48.0).clamp(0.0, width));
                    let popup_top = ui.cursor().top();
                    let heading = if details.error.is_some() { "Ошибка подготовки шейдеров" }
                        else { "Подготовка шейдеров" };
                    ui.strong(heading);
                    ui.add(egui::ProgressBar::new(done as f32 / total.max(1) as f32)
                        .desired_width(300.0).text(format!("{done}/{total}")));
                    ui.label(format!("{:.1} с · {} запросов к драйверу · {} из памяти",
                        details.elapsed_ms as f64 / 1000.0,
                        details.pipelines.iter().filter(|p| matches!(p.preparation, Prep::DriverRequest { .. })).count(),
                        details.pipelines.iter().filter(|p| matches!(p.preparation, Prep::RegistryReuse)).count()));
                    ui.label(match &details.cache {
                        Cache::Loaded { .. } => "Дисковый кэш принят wgpu",
                        Cache::Cold(_) => "Холодный запуск: кэш отсутствовал",
                        Cache::ReadFailed { .. } => "Ошибка чтения дискового кэша",
                        Cache::Rejected { .. } => "Старый кэш отклонён wgpu",
                        _ => "Дисковый кэш недоступен",
                    });
                    if running {
                        ui.label(&details.stage);
                        if let Some(p) = details.pipelines.last().filter(|p| p.elapsed_ms.is_none()) {
                            ui.label(&p.name);
                        }
                        if let Some(reason) = details.cache_diagnostics.first() {
                            ui.label(reason);
                        }
                    }
                    if let Some(error) = &details.error {
                        ui.colored_label(egui::Color32::LIGHT_RED, "Подготовка остановлена. Открытие мира заблокировано.");
                        ui.colored_label(egui::Color32::LIGHT_RED, &details.stage);
                        if let Some(p) = details.pipelines.iter().rev().find(|p| p.failed) {
                            ui.colored_label(egui::Color32::LIGHT_RED, &p.name);
                        }
                        egui::ScrollArea::vertical().id_salt("shader_error").max_height(100.0)
                            .show(ui, |ui| { ui.label(error); });
                    }
                    if !details.warnings.is_empty() {
                        ui.label(format!("Предупреждения: {}", details.warnings.len()));
                    }
                    egui::CollapsingHeader::new("Подробности кэша и пайплайнов")
                        .id_salt("shader_diagnostics_header")
                        .default_open(false)
                        .show(ui, |ui| {
                            egui::ScrollArea::vertical().id_salt("shader_diagnostics").max_height(shader_details_max_height(
                                ctx.content_rect().height(), ui.cursor().top() - popup_top,
                            ))
                                .show(ui, |ui| {
                                    for reason in &details.cache_diagnostics { ui.label(reason); }
                                    match &details.cache {
                                        Cache::Unavailable => { ui.label("Дисковый кэш недоступен"); }
                                        Cache::Disabled(reason) => { ui.label(format!("Кэш отключён: {reason}")); }
                                        Cache::Cold(path) => { ui.label(format!("Холодный запуск: файл не найден\n{path}")); }
                                        Cache::Loaded { path, bytes } => {
                                            ui.label(format!("Загружен кэш: {:.2} МиБ\n{path}", *bytes as f64 / 1048576.0));
                                            ui.label("wgpu принял файл; попадание отдельных пайплайнов зависит от драйвера.");
                                        }
                                        Cache::ReadFailed { path, error } => {
                                            ui.colored_label(egui::Color32::LIGHT_RED, format!("Ошибка чтения кэша: {error}\n{path}"));
                                        }
                                        Cache::Rejected { path, error } => {
                                            ui.colored_label(egui::Color32::YELLOW, format!("Кэш отклонён wgpu: {error}\n{path}"));
                                        }
                                    }
                                    ui.label("Время запроса включает ожидание драйвера и очереди компиляции.");
                                    for warning in &details.warnings { ui.colored_label(egui::Color32::YELLOW, warning); }
                                    for p in details.pipelines.iter().rev() {
                                        ui.separator();
                                        let status = if p.failed { "Ошибка" } else if p.elapsed_ms.is_none() { "Подготовка" }
                                            else if matches!(p.preparation, Prep::RegistryReuse) { "Из памяти" } else { "Готов" };
                                        let duration = p.elapsed_ms.map_or(String::new(), |ms| format!(" · {ms} мс"));
                                        ui.label(format!("{status}{duration} · {}", p.name));
                                        ui.label(match p.preparation {
                                            Prep::RegistryReuse => "Готовый пайплайн уже есть в реестре текущего процесса",
                                            Prep::DriverRequest { cache_offered } => cache_reason(cache_offered),
                                        });
                                    }
                                });
                        });
                });
            });
    }
}

pub(crate) fn draw_game_version(ctx: &egui::Context) {
    egui::Area::new(egui::Id::new("game_version_label"))
        .anchor(egui::Align2::RIGHT_TOP, [-10.0, 3.0])
        .order(egui::Order::Foreground)
        .interactable(false)
        .show(ctx, |ui| {
            ui.label(egui::RichText::new(vi_core::version::GAME_VERSION).size(12.0).weak());
        });
}

#[cfg(debug_assertions)]
fn playtime_label(elapsed: std::time::Duration) -> String {
    let minutes = elapsed.as_secs() / 60;
    format!("{:02}:{:02}", minutes / 60, minutes % 60)
}

#[cfg(all(test, debug_assertions))]
#[test]
fn playtime_formats_elapsed_hours_and_whole_minutes() {
    use std::time::Duration;

    assert_eq!(playtime_label(Duration::from_secs(59)), "00:00");
    assert_eq!(playtime_label(Duration::from_secs(3_661)), "01:01");
    assert_eq!(playtime_label(Duration::from_secs(360_000)), "100:00");
}

/// Shared save card for the single-player browser and the owner’s lobby selector.
/// Keep metadata, compatibility notices and dimensions identical in both menus.
fn draw_save_card(ui: &mut egui::Ui, entry: &SaveEntry, selected: bool, enabled: bool) -> bool {
    let detail = entry.config.as_ref().map(|config| format!(
        "Seed {} · радиус {:.1} м", config.seed,
        config.radius_voxels as f32 * vi_core::units::WORLD_VOXEL_SIZE_M,
    )).unwrap_or_default();
    let time = entry.header.as_ref().map(|header| {
        #[cfg(debug_assertions)]
        let time = playtime_label(std::time::Duration::from_millis(header.playtime_ms.unwrap_or_default()));
        #[cfg(not(debug_assertions))]
        let time = format!("{:.0} мин", header.time_s / 60.0);
        let id = header.save_id.as_str();
        format!(" · {time} · {}", id.get(..8).unwrap_or(id))
    }).unwrap_or_default();
    let label = format!(
        "{}\n{detail}{time} · версия {} · генерация {}{}",
        entry.name,
        vi_core::version::version_label(entry.game_version()),
        vi_core::version::version_label(entry.generation_version().as_deref()),
        if entry.legacy { " · прежний формат" } else { "" },
    );
    let block = entry.version_block();
    let mut text = egui::RichText::new(label);
    if block.is_some() {
        text = text.color(egui::Color32::GRAY);
    }
    let clicked = ui.add_enabled_ui(enabled, |ui| {
        ui.add_sized(
            [ui.available_width().min(760.0), 62.0],
            egui::Button::new(text).selected(selected),
        ).clicked()
    }).inner;
    if let Some(reason) = &block {
        ui.colored_label(egui::Color32::GRAY, format!("Недоступно: {reason}"));
    }
    if let Some(error) = &entry.error {
        ui.colored_label(egui::Color32::LIGHT_RED, error);
    }
    ui.add_space(6.0);
    clicked
}

fn lobby_save_compatible(entry: &SaveEntry) -> bool {
    entry.error.is_none() && entry.version_block().is_none()
}

fn draw_world_rules(ui: &mut egui::Ui, rules: &mut WorldRules, physics: &PhysicsConfig) {
    ui.checkbox(&mut rules.day_night_cycle, "Смена дня и ночи");
    let mut seconds = rules.day_length(physics).round().clamp(10.0, 86400.0) as u32;
    if ui.add(egui::Slider::new(&mut seconds, WorldRules::DAY_LENGTH_RANGE).logarithmic(true)
        .text("Сутки, сек")).changed() { rules.day_length_s = Some(seconds); }
    ui.add(egui::Slider::new(&mut rules.simulation_radius_m, WorldRules::SIMULATION_RADIUS_RANGE)
        .text("Радиус симуляции, м")).on_hover_text("Большой радиус увеличивает нагрузку симуляции у всех игроков.");
    ui.small("Правила сохраняются в мире и действуют для всех игроков.");
}

pub struct MainMenu {
    pub active: bool,
    pub in_game: bool,
    pub network_active: bool,
    pub network_host: bool,
    #[cfg(debug_assertions)]
    pub(crate) playtime: std::time::Duration,
    pub loading: Option<String>,
    pub error: Option<String>,
    pub lobby_selection_pending: bool,
    screen: Screen,
    root: PathBuf,
    entries: Vec<SaveEntry>,
    selected: Option<usize>,
    delete_target: Option<PathBuf>,
    seed: String,
    radius_voxels: u32,
    new_rules: WorldRules,
    lobby_rules: Option<(Option<PathBuf>, WorldRules)>,
    lobby_tutorial_enabled: bool,
    pub live_rules: WorldRules,
    pub live_physics: PhysicsConfig,
    running_rules: WorldRules,
    join_code: Option<String>,
    nickname: String,
    lobby: Option<LobbyView>,
    lobby_chat_input: String,
    lobby_chat_lines: VecDeque<(String, String)>,
    reconnect_ticket: Option<ReconnectTicket>,
    reconnect_confirmed: Option<Instant>,
    reconnect_next_probe: Instant,
    reconnect_probe_pending: bool,
    lobby_entries: Vec<SaveEntry>,
    lobby_catalog_requested: bool,
    lobby_save_catalog: Option<std::sync::mpsc::Receiver<anyhow::Result<Vec<SaveEntry>>>>,
}
impl MainMenu {
    pub fn new(root: PathBuf, config: WorldConfig) -> Self {
        let nickname = match std::fs::read_to_string(root.join("nickname.txt")) {
            Ok(name) => normalize_lobby_name(&name),
            Err(error) => {
                if error.kind() != std::io::ErrorKind::NotFound {
                    log::warn!("Failed to read the local nickname: {error}");
                }
                String::new()
            }
        };
        let reconnect_ticket = ReconnectTicket::read(&root);
        Self {
            active: true,
            in_game: false,
            network_active: false,
            network_host: false,
            #[cfg(debug_assertions)]
            playtime: std::time::Duration::ZERO,
            loading: None,
            error: None,
            lobby_selection_pending: false,
            screen: Screen::Main,
            root,
            entries: Vec::new(),
            selected: None,
            delete_target: None,
            seed: config.seed.to_string(),
            radius_voxels: 2048,
            new_rules: WorldRules::default(),
            lobby_rules: None,
            lobby_tutorial_enabled: true,
            live_rules: config.rules,
            live_physics: config.physics.clone(),
            running_rules: config.rules,
            join_code: None,
            nickname,
            lobby: None,
            lobby_chat_input: String::new(),
            lobby_chat_lines: VecDeque::new(),
            reconnect_ticket,
            reconnect_confirmed: None,
            reconnect_next_probe: Instant::now(),
            reconnect_probe_pending: false,
            lobby_entries: Vec::new(),
            lobby_catalog_requested: false,
            lobby_save_catalog: None,
        }
    }
    fn save_nickname(&mut self) -> String {
        let name = normalize_lobby_name(&self.nickname);
        if let Err(error) = std::fs::create_dir_all(&self.root).and_then(|_| std::fs::write(self.root.join("nickname.txt"), &name)) {
            log::warn!("Failed to save the local nickname: {error}");
            self.error = Some("Не удалось сохранить ник на этом компьютере.".into());
        }
        name
    }
    /// Called only on an explicit intentional leave, not after a network fault.
    pub(crate) fn forget_reconnect(&mut self) {
        self.reconnect_ticket = None;
        self.reconnect_confirmed = None;
        self.reconnect_probe_pending = false;
        match std::fs::remove_file(self.root.join(RECONNECT_FILE)) {
            Err(error) if error.kind() != std::io::ErrorKind::NotFound => log::warn!("Failed to clear reconnect ticket: {error}"),
            _ => {}
        }
    }

    fn probe_due(&mut self, now: Instant) -> Option<Action> {
        if self.reconnect_probe_pending || now < self.reconnect_next_probe { return None; }
        let ticket = self.reconnect_ticket.clone()?;
        self.reconnect_probe_pending = true;
        Some(Action::ProbeReconnect(ticket))
    }

    fn confirmed_reconnect(&self, now: Instant) -> Option<ReconnectTicket> {
        let confirmed = self.reconnect_confirmed?;
        if now.saturating_duration_since(confirmed) >= RECONNECT_CONFIRMATION_TTL { return None; }
        self.reconnect_ticket.clone()
    }

    pub(crate) fn reconnect_probed(&mut self, ticket: &ReconnectTicket, active: bool, observed: Instant) {
        if self.reconnect_ticket.as_ref() != Some(ticket) { return; }
        self.reconnect_probe_pending = false;
        let now = Instant::now();
        self.reconnect_confirmed = (active && self.lobby.is_none()
            && now.saturating_duration_since(observed) < RECONNECT_CONFIRMATION_TTL).then_some(observed);
        self.reconnect_next_probe = now + RECONNECT_PROBE_INTERVAL;
    }

    pub(crate) fn reconnect_probe_failed(&mut self) {
        self.reconnect_probe_pending = false;
        self.reconnect_confirmed = None;
        self.reconnect_next_probe = Instant::now() + RECONNECT_PROBE_INTERVAL;
    }

    pub(crate) fn open_multiplayer_lobby(&mut self) {
        self.active = true;
        self.in_game = false;
        self.screen = Screen::Multiplayer;
        self.loading = None;
        self.error = None;
        self.lobby_selection_pending = false;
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
        self.reconnect_confirmed = None;
        self.reconnect_next_probe = Instant::now();
    }
    pub fn back(&mut self) -> Option<Action> {
        if self.join_code.take().is_some() {
            return None;
        }
        if self.loading.is_some() {
            return None;
        }
        if self.screen == Screen::Multiplayer && self.lobby.is_some() {
            return Some(Action::LeaveLobby);
        }
        if self.screen != Screen::Main {
            self.reconnect_confirmed = None;
            self.reconnect_next_probe = Instant::now();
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

    fn reset_lobby_chat_if_changed(&mut self, next_lobby: Option<&str>) {
        if self.lobby.as_ref().map(|view| view.lobby_id.as_str()) != next_lobby {
            self.lobby_chat_input.clear();
            self.lobby_chat_lines.clear();
        }
    }

    pub(crate) fn receive_lobby_chat(&mut self, lobby_id: &str, name: String, text: String) {
        if !self.lobby.as_ref().is_some_and(|view| view.lobby_id == lobby_id) { return; }
        if self.lobby_chat_lines.len() >= 128 { self.lobby_chat_lines.pop_front(); }
        self.lobby_chat_lines.push_back((name, text));
    }

    #[cfg(vi_eos)]
    pub fn update_lobby(&mut self, lobby: Option<LobbyView>) {
        self.reset_lobby_chat_if_changed(lobby.as_ref().map(|view| view.lobby_id.as_str()));
        let same_owner_lobby = self.lobby.as_ref().zip(lobby.as_ref()).is_some_and(|(previous, next)| {
            previous.code == next.code && previous.local_id == next.local_id
                && previous.owner_id == next.owner_id && next.local_id == next.owner_id
        });
        if !same_owner_lobby {
            self.lobby_entries.clear();
            self.lobby_rules = None;
            self.lobby_tutorial_enabled = true;
            self.lobby_catalog_requested = false;
            self.lobby_save_catalog = None;
        }
        if let Some(view) = &lobby {
            self.reconnect_confirmed = None;
            // The former owner may reconnect after EOS migrates a surviving
            // lobby. Intentional Leave still clears this ticket explicitly.
            let ticket = ReconnectTicket {
                code: view.code.clone(), lobby_id: view.lobby_id.clone(), owner_id: view.owner_id.clone(),
            };
            if ticket.valid() && self.reconnect_ticket.as_ref() != Some(&ticket) {
                if let Err(error) = ticket.write(&self.root) { log::warn!("Could not persist reconnect ticket: {error:#}"); }
                self.reconnect_ticket = Some(ticket);
                self.reconnect_probe_pending = false;
            }
        } else if self.lobby.is_some() {
            self.reconnect_confirmed = None;
            self.reconnect_next_probe = Instant::now();
        }
        self.lobby = lobby;
    }

    fn request_lobby_catalog(&mut self, ctx: &egui::Context) {
        if self.lobby_save_catalog.is_some() {
            return;
        }
        self.lobby_catalog_requested = true;
        let (tx, rx) = std::sync::mpsc::channel();
        let root = self.root.clone();
        let ctx = ctx.clone();
        match std::thread::Builder::new().name("lobby-save-catalog".into()).spawn(move || {
            let _ = tx.send(save::list_saves(&root));
            ctx.request_repaint();
        }) {
            Ok(_) => self.lobby_save_catalog = Some(rx),
            Err(error) => self.error = Some(format!("Не удалось открыть список сохранений: {error}")),
        }
    }

    fn poll_lobby_catalog(&mut self, ctx: &egui::Context) {
        if !self.lobby.as_ref().is_some_and(|lobby| lobby.local_id == lobby.owner_id) {
            return;
        }
        if !self.lobby_catalog_requested {
            self.request_lobby_catalog(ctx);
        }
        if let Some(catalog) = &self.lobby_save_catalog {
            use std::sync::mpsc::TryRecvError;
            match catalog.try_recv() {
                Ok(Ok(entries)) => {
                    self.lobby_entries = entries;
                    self.lobby_save_catalog = None;
                }
                Ok(Err(error)) => {
                    self.error = Some(format!("Не удалось прочитать сохранения: {error:#}"));
                    self.lobby_save_catalog = None;
                }
                Err(TryRecvError::Disconnected) => {
                    self.error = Some("Чтение списка сохранений прервано.".into());
                    self.lobby_save_catalog = None;
                }
                Err(TryRecvError::Empty) => {}
            }
        }
    }

    fn draw_lobby_chat(ui: &mut egui::Ui, lobby_id: &str, input: &mut String,
        lines: &VecDeque<(String, String)>) -> Option<Action> {
        ui.separator();
        ui.heading("Чат лобби");
        egui::ScrollArea::vertical().id_salt("lobby-chat-lines").max_height(100.0)
            .stick_to_bottom(true).show(ui, |ui| {
                if lines.is_empty() { ui.small("Сообщений пока нет"); }
                for (name, text) in lines {
                    ui.label(format!("{name}: {text}"));
                }
            });
        let field = ui.add(egui::TextEdit::singleline(input)
            .id(egui::Id::new("lobby-chat-input")).desired_width(f32::INFINITY)
            .char_limit(crate::debug_console::MAX_CHAT_CHARS).hint_text("Сообщение"));
        let enter = field.lost_focus() && ui.input(|events| events.key_pressed(egui::Key::Enter));
        let valid = crate::debug_console::valid_chat_text(input.trim());
        let send = ui.add_enabled(valid, egui::Button::new("Отправить")).clicked();
        if valid && (enter || send) {
            let text = std::mem::take(input).trim().to_owned();
            field.request_focus();
            Some(Action::SendLobbyChat { lobby_id: lobby_id.to_owned(), text })
        } else { None }
    }

    fn draw_multiplayer(&mut self, ui: &mut egui::Ui) -> Option<Action> {
        self.poll_lobby_catalog(ui.ctx());
        ui.with_layout(egui::Layout::top_down(egui::Align::Min), |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(12.0, 10.0);
            let wide_button = |ui: &mut egui::Ui, label: &str| {
                ui.add_sized([ui.available_width(), 38.0], egui::Button::new(label)).clicked()
            };
            let amber = egui::Color32::from_rgb(240, 178, 76);
            let muted = egui::Color32::from_rgb(165, 178, 192);
            ui.label(egui::RichText::new("МУЛЬТИПЛЕЕР").size(23.0).strong().color(amber));
            ui.add_space(6.0);
            if !cfg!(any(vi_eos, test)) {
                ui.label(egui::RichText::new("Мультиплеер недоступен: эта сборка не содержит EOS SDK.").color(muted));
                if wide_button(ui, "Назад") { return self.back(); }
                return None;
            }
            let Some(lobby) = &self.lobby else {
                ui.label(egui::RichText::new("Создай лобби или подключись по коду").color(muted));
                ui.label("Твой ник");
                let nickname = ui.add_sized(
                    [ui.available_width(), 32.0],
                    egui::TextEdit::singleline(&mut self.nickname)
                        .hint_text("До 24 символов").char_limit(24),
                );
                if nickname.changed() {
                    self.save_nickname();
                }
                ui.add_space(10.0);
                #[cfg(vi_eos)]
                if let Some(ticket) = self.confirmed_reconnect(Instant::now()) {
                    ui.label(format!("Предыдущее лобби: {}", ticket.code));
                    if wide_button(ui, "Переподключиться") {
                        self.error = None;
                        self.reconnect_confirmed = None; // subsequent join must revalidate
                        return Some(Action::ReconnectLobby(ticket, normalize_lobby_name(&self.nickname)));
                    }
                    ui.add_space(6.0);
                }
                if wide_button(ui, "Создать лобби") {
                    self.error = None;
                    return Some(Action::CreateLobby(normalize_lobby_name(&self.nickname)));
                }
                if wide_button(ui, "Подключиться") {
                    self.error = None;
                    self.join_code = Some(String::new());
                }
                ui.add_space(8.0);
                if wide_button(ui, "Назад") {
                    return self.back();
                }
                #[cfg(vi_eos)]
                if self.join_code.is_none() && self.loading.is_none() {
                    if let Some(action) = self.probe_due(Instant::now()) { return Some(action); }
                }
                return None;
            };

            ui.horizontal_wrapped(|ui| {
                ui.label("Код лобби");
                ui.label(egui::RichText::new(&lobby.code).monospace().size(28.0).strong().color(amber));
                if ui.button("Копировать код").clicked() {
                    ui.ctx().copy_text(lobby.code.clone());
                }
            });
            let mut apply_name = false;
            ui.label("Твой ник");
            ui.horizontal_wrapped(|ui| {
                let edit_width = ui.available_width().min(280.0);
                ui.add_sized([edit_width, 30.0],
                    egui::TextEdit::singleline(&mut self.nickname)
                        .hint_text("До 24 символов").char_limit(24));
                let name = normalize_lobby_name(&self.nickname);
                apply_name = ui.add_enabled(!name.is_empty(), egui::Button::new("Сохранить")).clicked();
            });
            if apply_name {
                return Some(Action::SetLobbyName(self.save_nickname()));
            }

            if let Some(action) = Self::draw_lobby_chat(ui, &lobby.lobby_id, &mut self.lobby_chat_input, &self.lobby_chat_lines) {
                return Some(action);
            }
            ui.add_space(8.0);
            ui.separator();
            ui.heading("Мир");
            let is_owner = lobby.local_id == lobby.owner_id;
            let has_save = lobby.save_name.is_some();
            ui.label(lobby.save_name.as_deref().unwrap_or("Новый стандартный мир"));
            if lobby.running {
                ui.colored_label(amber, "Игра идёт. Вы в лобби; дождитесь возвращения хоста, чтобы начать новую синхронную сессию.");
                ui.separator();
                ui.heading("Игроки");
                for member in &lobby.members {
                    ui.label(if member.id == lobby.owner_id { format!("{} · Создатель", member.name) } else { member.name.clone() });
                }
                ui.add_space(12.0);
                return wide_button(ui, "Покинуть лобби").then_some(Action::LeaveLobby);
            }
            // The owner always sees the same save cards as in the single-player browser.
            // Keep the new standard world selected by default; choosing a save is optional.
            let mut refresh_catalog = false;
            if is_owner {
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.heading("Сохранения (необязательно)");
                    refresh_catalog = ui.add_enabled(
                        self.lobby_save_catalog.is_none() && !self.lobby_selection_pending,
                        egui::Button::new("Обновить список"),
                    ).clicked();
                });
                let can_select = !self.lobby_selection_pending;
                if ui.add_enabled(
                    can_select,
                    egui::Button::new("Создать новый стандартный мир")
                        .selected(!has_save)
                        .min_size(egui::vec2(ui.available_width(), 38.0)),
                ).clicked() && has_save {
                    self.lobby_rules = Some((None, WorldRules::default()));
                    self.lobby_tutorial_enabled = true;
                    return Some(Action::SelectLobbyNewWorld(WorldRules::default(), true));
                }

                if self.lobby_save_catalog.is_some() {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Читаем список сохранений…");
                    });
                } else if self.lobby_entries.is_empty() {
                    ui.label("Сохранений пока нет. Можно создать новую Луну.");
                } else {
                    let chosen = egui::ScrollArea::vertical()
                        .id_salt("lobby-world-list")
                        .max_height(240.0)
                        .show(ui, |ui| {
                            for entry in &self.lobby_entries {
                                let selected = lobby.selected_save_path.as_ref() == Some(&entry.path);
                                if draw_save_card(ui, entry, selected, can_select && lobby_save_compatible(entry))
                                    && !selected {
                                    return Some(entry.clone());
                                }
                            }
                            None
                        }).inner;
                    if let Some(entry) = chosen {
                        let rules = entry.config.as_ref().map_or_else(WorldRules::default, |c| c.rules);
                        self.lobby_rules = Some((Some(entry.path.clone()), rules));
                        self.lobby_tutorial_enabled = entry.header.as_ref().and_then(|h| h.multiplayer_tutorial_enabled).unwrap_or(true);
                        return Some(Action::SelectLobbySave(entry, None, None));
                    }
                }
                let selected = lobby.selected_save_path.as_ref().and_then(|path| self.lobby_entries.iter().find(|entry| &entry.path == path)).cloned();
                if !has_save || selected.is_some() {
                    let key = selected.as_ref().map(|entry| entry.path.clone());
                    let physics = selected.as_ref().and_then(|entry| entry.config.as_ref()).map_or_else(PhysicsConfig::default, |c| c.physics.clone());
                    if self.lobby_rules.as_ref().is_none_or(|(path, _)| path != &key) {
                        let rules = selected.as_ref().and_then(|entry| entry.config.as_ref()).map_or_else(WorldRules::default, |c| c.rules);
                        self.lobby_rules = Some((key, rules));
                        self.lobby_tutorial_enabled = selected.as_ref().and_then(|entry| entry.header.as_ref()).and_then(|h| h.multiplayer_tutorial_enabled).unwrap_or(true);
                    }
                    ui.separator();
                    ui.heading("Правила мира");
                    let draft = &mut self.lobby_rules.as_mut().unwrap().1;
                    ui.add_enabled_ui(can_select, |ui| draw_world_rules(ui, draft, &physics));
                    let tutorial_changed = ui.add_enabled(can_select, egui::Checkbox::new(&mut self.lobby_tutorial_enabled, "Обучение для новых игроков")).changed();
                    ui.label("Высадка в капсуле сохраняется даже без обучения.");
                    let apply_rules = ui.add_enabled(can_select, egui::Button::new("Применить правила (сбросить готовность)")).clicked();
                    if tutorial_changed || apply_rules {
                        return Some(match selected {
                            Some(entry) => Action::SelectLobbySave(entry, Some(*draft), Some(self.lobby_tutorial_enabled)),
                            None => Action::SelectLobbyNewWorld(*draft, self.lobby_tutorial_enabled),
                        });
                    }
                }
            }

            let ready_count = lobby.members.iter().filter(|member| member.ready).count();
            let member_count = lobby.members.len();
            if self.lobby_selection_pending {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Применяем выбор мира…");
                });
            } else if lobby.save_verified {
                ui.colored_label(egui::Color32::LIGHT_GREEN, "Копия мира подготовлена.");
            } else {
                let status = match (member_count, ready_count == member_count, has_save) {
                    (0, _, _) => "Ожидаем подключения к лобби.",
                    (1, false, _) => "Можно начать одному. Нажмите «Готов» для подготовки мира.",
                    (_, false, false) => "Когда все будут готовы, создадим новую Луну.",
                    (_, false, true) => "Когда все будут готовы, загрузим выбранное сохранение.",
                    (_, true, false) => "Создаём новую Луну и передаём её игрокам…",
                    (_, true, true) => "Загружаем сохранение и передаём его игрокам…",
                };
                ui.label(egui::RichText::new(status).color(muted));
            }
            let can_start = is_owner && member_count >= 1 && ready_count == member_count
                && lobby.save_verified && !self.lobby_selection_pending;
            let play = egui::Button::new(if is_owner { "Играть" } else { "Ожидаем запуска создателем" })
                .min_size(egui::vec2(ui.available_width(), 38.0));
            if ui.add_enabled(can_start, play).clicked() {
                return Some(Action::StartLobbyGame);
            }

            // Keep the roster and readiness controls available below the bounded save list.
            ui.add_space(8.0);
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.heading("Игроки");
                ui.label(format!("Готовы: {} из {}", ready_count, member_count));
            });
            for member in &lobby.members {
                let mut action = None;
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new(&member.name).strong());
                    if member.id == lobby.owner_id {
                        ui.small("Создатель");
                    }
                    ui.colored_label(if member.ready { egui::Color32::LIGHT_GREEN } else { amber },
                        if member.ready { "Готов" } else { "Не готов" });
                    if member.id == lobby.local_id {
                        if ui.add_sized([140.0, 36.0], egui::Button::new(
                            if member.ready { "Снять готовность" } else { "Готов" }
                        ).fill(egui::Color32::from_rgb(100, 72, 35))).clicked() {
                            action = Some(Action::ToggleLobbyReady(!member.ready));
                        }
                    } else if is_owner && ui.button("Исключить").clicked() {
                        action = Some(Action::KickLobbyMember(member.id.clone()));
                    }
                });
                if action.is_some() {
                    return action;
                }
            }
            if refresh_catalog {
                self.request_lobby_catalog(ui.ctx());
            }
            ui.add_space(12.0);
            wide_button(ui, "Покинуть лобби").then_some(Action::LeaveLobby)
        }).inner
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
            Screen::New | Screen::WorldRules => 400.0,
            Screen::Multiplayer => 600.0,
        }
        .min((viewport.width() - 48.0).max(160.0));
        let mut delete_confirmed = false;
        let mut delete_cancelled = false;
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(egui::Color32::from_rgb(10, 15, 24)))
            .show(root, |_| {});
        let window = egui::Window::new("Главное меню");
        let window = if self.screen == Screen::Multiplayer {
            window.id(egui::Id::new(("multiplayer_content", self.lobby.is_some())))
                .default_height((viewport.height() - 48.0).max(120.0))
        } else {
            window.id(egui::Id::new("main_menu_content"))
        };
        window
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
                                #[cfg(debug_assertions)]
                                if self.in_game {
                                    ui.label(format!("Время в мире · {}", playtime_label(self.playtime)));
                                }
                                if self.in_game && button(ui, "Продолжить") {
                                    action = Some(Action::Resume);
                                }
                                if self.network_active {
                                    if self.network_host && button(ui, "Вернуться в лобби") { action = Some(Action::ReturnToLobby); }
                                    if button(ui, "Выйти из сетевой игры") { action = Some(Action::LeaveLobby); }
                                } else {
                                    if button(ui, "Новая игра") {
                                        self.screen = Screen::New;
                                        self.radius_voxels = 2048;
                                        self.new_rules = WorldRules::default();
                                        self.seed = crate::worldgen::random_seed().to_string();
                                    }
                                    if button(ui, "Загрузить игру") {
                                        self.refresh();
                                        self.screen = Screen::Saves;
                                    }
                                    if button(ui, "Мультиплеер") {
                                        self.screen = Screen::Multiplayer;
                                        self.error = None;
                                        self.reconnect_confirmed = None;
                                        self.reconnect_next_probe = Instant::now();
                                    }
                                }
                                if self.in_game && button(ui, "Правила мира") {
                                    self.running_rules = self.live_rules;
                                    self.screen = Screen::WorldRules;
                                }
                                if button(ui, "Настройки") {
                                    action = Some(Action::Settings);
                                }
                                if button(ui, "Выйти из игры") {
                                    action = Some(Action::Exit);
                                }
                            }
                            Screen::WorldRules => {
                                ui.heading("Правила мира");
                                let can_edit = !self.network_active || self.network_host;
                                if !can_edit {
                                    self.running_rules = self.live_rules;
                                    ui.label("Менять правила может только создатель мира.");
                                }
                                ui.add_enabled_ui(can_edit, |ui| draw_world_rules(ui, &mut self.running_rules, &self.live_physics));
                                if ui.add_enabled(can_edit, egui::Button::new("Применить")).clicked() {
                                    action = Some(Action::ChangeWorldRules(self.running_rules));
                                    self.screen = Screen::Main;
                                }
                                if ui.button("Назад").clicked() { self.screen = Screen::Main; }
                            }
                            Screen::Multiplayer => {
                                egui::Frame::new()
                                    .fill(egui::Color32::from_rgb(27, 38, 51))
                                    .inner_margin(16.0)
                                    .show(ui, |ui| {
                                        ui.set_width((width - 32.0).max(0.0));
                                        action = self.draw_multiplayer(ui);
                                    });
                            }
                            Screen::Saves => {
                                ui.heading("Сохранения");
                                ui.add_space(12.0);
                                if self.entries.is_empty() {
                                    ui.label("Сохранений пока нет. Создайте новую Луну.");
                                }
                                egui::ScrollArea::vertical()
                                    .max_height((viewport.height() - 420.0).clamp(40.0, 760.0))
                                    .show(ui, |ui| {
                                        for (i, entry) in self.entries.iter().enumerate() {
                                            if draw_save_card(ui, entry, self.selected == Some(i), true) {
                                                self.selected = Some(i);
                                            }
                                        }
                                    });
                                ui.add_space(10.0);
                                let selected = self.selected.and_then(|i| self.entries.get(i));
                                if ui
                                    .add_enabled(
                                        selected.is_some_and(|e| e.error.is_none() && e.version_block().is_none()),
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
                                ui.add_space(12.0);
                                ui.label("Радиус мира в вокселях");
                                ui.scope(|ui| {
                                    ui.spacing_mut().slider_width = form_width - 80.0;
                                    ui.add(egui::Slider::new(&mut self.radius_voxels, 2048..=16384)
                                        .logarithmic(true));
                                });
                                ui.label(format!(
                                    "Диаметр Луны ≈ {:.1} м",
                                    2.0 * self.radius_voxels as f32 * vi_core::units::WORLD_VOXEL_SIZE_M,
                                ));
                                if self.radius_voxels > 5000 {
                                    ui.colored_label(egui::Color32::LIGHT_YELLOW,
                                        "Большой мир требует больше памяти и дольше создаётся.");
                                }
                                ui.separator();
                                ui.heading("Правила нового мира");
                                draw_world_rules(ui, &mut self.new_rules, &PhysicsConfig::default());
                                ui.add_space(16.0);
                                let seed = self.seed.parse::<u32>().ok();
                                let valid = seed.is_some();
                                if ui
                                    .add_enabled(
                                        valid,
                                        egui::Button::new("Создать и начать")
                                            .min_size(egui::vec2(form_width, 44.0)),
                                    )
                                    .clicked()
                                {
                                    if let Some(seed) = seed {
                                        action = Some(Action::Create {
                                            name: format!("Луна {seed}"),
                                            config: WorldConfig {
                                                radius_voxels: self.radius_voxels,
                                                rules: self.new_rules,
                                                heightmap_resolution: Some(crate::worldgen::heightmap_for_radius(self.radius_voxels)),
                                                ..crate::worldgen::config_for_seed(seed)
                                            },
                                        });
                                    }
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
        if let Some(code) = self.join_code.as_mut() {
            let modal = egui::Modal::new(egui::Id::new("lobby code")).show(&ctx, |ui| {
                ui.heading("Подключиться к лобби");
                ui.label("Введите код из 6 символов (A–Z, 0–9).");
                let input = ui.text_edit_singleline(code);
                if !input.has_focus() {
                    input.request_focus();
                }
                if input.changed() {
                    *code = filter_lobby_code(code);
                }
                ui.button("Отмена").clicked()
            });
            if modal.inner || modal.should_close() {
                self.join_code = None;
            } else if code.len() == LOBBY_CODE_LEN {
                action = self.join_code.take().map(|code| Action::JoinLobby(code, normalize_lobby_name(&self.nickname)));
            }
        }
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

    fn reconnect_ticket() -> ReconnectTicket {
        ReconnectTicket {
            code: "ABC123".into(),
            lobby_id: "exact-old-lobby-id".into(),
            owner_id: "0123456789abcdef0123456789abcdef".into(),
        }
    }

    #[test]
    fn reconnect_ticket_survives_restart_but_is_never_confirmation() {
        let root = std::env::temp_dir().join(format!("vi-reconnect-ticket-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let ticket = reconnect_ticket();
        ticket.write(&root).unwrap();
        assert_eq!(ReconnectTicket::read(&root), Some(ticket.clone()));
        let mut menu = MainMenu::new(root.clone(), WorldConfig::default());
        let now = Instant::now();
        assert!(menu.confirmed_reconnect(now).is_none());
        assert!(matches!(menu.probe_due(now), Some(Action::ProbeReconnect(found)) if found == ticket));
        assert!(menu.probe_due(now).is_none()); // only one in flight
        let mut different = ticket.clone();
        different.lobby_id = "different-instance".into();
        menu.reconnect_probed(&different, true, Instant::now());
        assert!(menu.confirmed_reconnect(Instant::now()).is_none());
        menu.reconnect_probed(&ticket, true, Instant::now());
        assert_eq!(menu.confirmed_reconnect(Instant::now()), Some(ticket.clone()));
        assert!(menu.probe_due(Instant::now()).is_none()); // rate limit
        assert!(menu.confirmed_reconnect(Instant::now() + RECONNECT_CONFIRMATION_TTL).is_none());
        menu.reconnect_probed(&ticket, true, Instant::now() - RECONNECT_CONFIRMATION_TTL);
        assert!(menu.confirmed_reconnect(Instant::now()).is_none());
        menu.reconnect_probed(&ticket, false, Instant::now());
        assert!(menu.confirmed_reconnect(Instant::now()).is_none());
        // Missing/failed discovery does not destroy local crash recovery data.
        assert_eq!(ReconnectTicket::read(&root), Some(ticket.clone()));
        let mut replacement = ticket.clone();
        replacement.code = "DEF456".into();
        replacement.write(&root).unwrap();
        assert_eq!(ReconnectTicket::read(&root), Some(replacement));
        menu.forget_reconnect();
        assert!(ReconnectTicket::read(&root).is_none());
        std::fs::write(root.join(RECONNECT_FILE), vec![b'x'; 1025]).unwrap();
        assert!(ReconnectTicket::read(&root).is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(vi_eos)]
    #[test]
    fn former_owner_keeps_reconnect_ticket_and_refreshes_migrated_owner() {
        let root = std::env::temp_dir().join(format!("vi-migration-ticket-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let original = reconnect_ticket();
        let successor = "abcdef0123456789abcdef0123456789".to_owned();
        let mut menu = MainMenu::new(root.clone(), WorldConfig::default());
        let view = |owner: String| LobbyView { code: original.code.clone(), lobby_id: original.lobby_id.clone(),
            running: false, local_id: original.owner_id.clone(), owner_id: owner, save_name: None,
            selected_save_path: None, save_verified: false, members: vec![] };
        menu.update_lobby(Some(view(original.owner_id.clone())));
        assert_eq!(ReconnectTicket::read(&root), Some(original.clone()));
        menu.update_lobby(None);
        assert_eq!(ReconnectTicket::read(&root), Some(original.clone()));
        menu.update_lobby(Some(view(successor.clone())));
        let migrated = ReconnectTicket::read(&root).unwrap();
        assert_eq!(migrated.lobby_id, original.lobby_id);
        assert_eq!(migrated.owner_id, successor);
        menu.forget_reconnect();
        assert!(ReconnectTicket::read(&root).is_none());
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn running_lobby_guest_shows_waiting_not_world_or_ready_controls() {
        let mut menu = MainMenu::new(std::env::temp_dir(), WorldConfig::default());
        menu.screen = Screen::Multiplayer;
        menu.lobby = Some(LobbyView {
            lobby_id: "test-lobby-id".into(), running: true,
            code: "ABC123".into(), local_id: "guest".into(), owner_id: "owner".into(),
            save_name: Some("Луна".into()), selected_save_path: None, save_verified: false,
            members: vec![
                LobbyMember { id: "owner".into(), name: "Хозяин".into(), ready: true, shaders: LobbyShaders::Ready },
                LobbyMember { id: "guest".into(), name: "Гость".into(), ready: false, shaders: LobbyShaders::Preparing },
            ],
        });
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 1000.0));
        let mut draw = || ctx.run_ui(egui::RawInput { screen_rect: Some(screen), ..Default::default() }, |ui| {
            assert!(menu.draw(ui).is_none());
        });
        draw().textures_delta.clear();
        let output = draw();
        let texts: Vec<_> = output.shapes.iter().filter_map(|shape| match &shape.shape {
            egui::Shape::Text(text) => Some(text.galley.text()), _ => None,
        }).collect();
        assert!(texts.iter().any(|text| text.starts_with("Игра идёт.")), "{texts:?}");
        assert!(texts.contains(&"Покинуть лобби"));
        assert!(texts.contains(&"Чат лобби"));
        assert!(texts.contains(&"Отправить"));
        assert!(!texts.contains(&"Готов"));
        assert!(!texts.contains(&"Играть"));
        assert!(!texts.contains(&"Исключить"));
    }

    #[test]
    fn lobby_chat_send_button_preserves_text_and_scope_once() {
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(640.0, 480.0));
        let mut input = "  /gamerule doDaylightCycle false  ".to_owned();
        let lines = VecDeque::new();
        let mut draw = |events| {
            let mut action = None;
            let mut output = ctx.run_ui(egui::RawInput { screen_rect: Some(screen), events, ..Default::default() }, |ui| {
                action = MainMenu::draw_lobby_chat(ui, "immutable-scope", &mut input, &lines);
            });
            // No renderer is attached to this UI-only test.
            output.textures_delta.clear();
            (output, action)
        };
        draw(vec![]);
        let (output, action) = draw(vec![]);
        assert!(action.is_none());
        let pos = output.shapes.iter().find_map(|shape| match &shape.shape {
            egui::Shape::Text(t) if t.galley.text() == "Отправить" => Some(t.pos + t.galley.size() * 0.5),
            _ => None,
        }).unwrap();
        let (_, press) = draw(vec![egui::Event::PointerMoved(pos), egui::Event::PointerButton {
            pos, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default(),
        }]);
        assert!(press.is_none());
        let (_, release) = draw(vec![egui::Event::PointerMoved(pos), egui::Event::PointerButton {
            pos, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default(),
        }]);
        assert!(matches!(release, Some(Action::SendLobbyChat { lobby_id, text })
            if lobby_id == "immutable-scope" && text == "/gamerule doDaylightCycle false"));
        assert!(draw(vec![]).1.is_none());
    }

    #[test]
    fn lobby_chat_history_is_bounded_and_never_crosses_lobby_identity() {
        let mut menu = MainMenu::new(std::env::temp_dir(), WorldConfig::default());
        menu.lobby = Some(LobbyView {
            code: "ABC123".into(), lobby_id: "first".into(), running: false,
            local_id: "a".into(), owner_id: "a".into(), save_name: None,
            selected_save_path: None, save_verified: false, members: vec![],
        });
        for i in 0..140 { menu.receive_lobby_chat("first", "a".into(), i.to_string()); }
        menu.receive_lobby_chat("wrong", "b".into(), "foreign".into());
        assert_eq!(menu.lobby_chat_lines.len(), 128);
        assert_eq!(menu.lobby_chat_lines.front().unwrap().1, "12");
        assert_eq!(menu.lobby_chat_lines.back().unwrap().1, "139");
        menu.lobby_chat_input = "draft".into();
        menu.reset_lobby_chat_if_changed(Some("first"));
        assert_eq!(menu.lobby_chat_input, "draft");
        menu.reset_lobby_chat_if_changed(Some("second"));
        assert!(menu.lobby_chat_input.is_empty() && menu.lobby_chat_lines.is_empty());
    }

    #[test]
    fn lobby_names_are_bounded_and_keep_unicode() {
        assert_eq!(normalize_lobby_name("  Лунный\n шахтёр  "), "Лунный шахтёр");
        assert_eq!(normalize_lobby_name("  \u{0}\t "), "");
        assert_eq!(normalize_lobby_name(&"🚀".repeat(30)), "🚀".repeat(24));
    }

    #[test]
    fn nickname_is_restored_from_user_data() {
        let root = std::env::temp_dir().join(format!("vi-nickname-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        assert!(!root.exists(), "first launch starts without a user-data directory");
        let mut menu = MainMenu::new(root.clone(), WorldConfig::default());
        menu.nickname = "  Лунный шахтёр ".into();
        menu.save_nickname();
        assert!(menu.error.is_none());

        let mut reopened = MainMenu::new(root.clone(), WorldConfig::default());
        assert_eq!(reopened.nickname, "Лунный шахтёр");
        reopened.nickname.clear();
        reopened.save_nickname();
        assert!(MainMenu::new(root.clone(), WorldConfig::default()).nickname.is_empty());
        std::fs::remove_file(root.join("nickname.txt")).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn lobby_dialog_submits_once_on_sixth_valid_character() {
        let mut menu = MainMenu::new(std::env::temp_dir(), WorldConfig::default());
        menu.screen = Screen::Multiplayer;
        menu.join_code = Some(String::new());
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 800.0));
        let mut frame = |events| {
            let mut action = None;
            let mut output = ctx.run_ui(egui::RawInput { screen_rect: Some(screen), events, ..Default::default() }, |ui| {
                action = menu.draw(ui);
            });
            output.textures_delta.clear();
            action
        };
        assert!(frame(Vec::new()).is_none());
        assert!(frame(vec![egui::Event::Text(" аa-b!9 c4".into())]).is_none());
        assert!(matches!(frame(vec![egui::Event::Text("d12".into())]), Some(Action::JoinLobby(code, name)) if code == "AB9C4D" && name.is_empty()));
        assert!(frame(Vec::new()).is_none());
    }
    #[cfg(debug_assertions)]
    #[test]
    fn pause_and_save_list_draw_elapsed_time_and_version() {
        let config = WorldConfig::default();
        let mut menu = MainMenu::new(std::env::temp_dir(), config.clone());
        menu.enter_game();
        menu.open();
        menu.playtime = std::time::Duration::from_secs(3_661);
        let header = serde_json::from_str(r#"{
            "version":6,"seed":1,"radius_voxels":64,"voxel_m":0.1,"ticks":0,"time_s":0.0,
            "save_id":"00000000000000000000000000000000","name":"Луна",
            "created_unix":0,"updated_unix":0,"playtime_ms":7320000
        }"#).unwrap();
        menu.entries.push(SaveEntry {
            path: "moon.sav".into(),
            name: "Луна".into(),
            config: Some(config),
            header: Some(header),
            error: None,
            legacy: false,
        });

        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 800.0));
        let render = |menu: &mut MainMenu| {
            let frame = || egui::RawInput { screen_rect: Some(screen), ..Default::default() };
            let mut draw = || ctx.run_ui(frame(), |ui| {
                menu.draw(ui);
                draw_game_version(&ctx);
            });
            draw().textures_delta.clear();
            draw().shapes
        };
        let pause = render(&mut menu);
        assert!(pause.iter().any(|shape| matches!(&shape.shape, egui::Shape::Text(text)
            if text.galley.text() == "Время в мире · 01:01")));
        assert!(pause.iter().any(|shape| matches!(&shape.shape, egui::Shape::Text(text)
            if text.galley.text() == vi_core::version::GAME_VERSION && text.pos.x > 900.0 && text.pos.y < 24.0)));

        menu.screen = Screen::Saves;
        let saves = render(&mut menu);
        assert!(saves.iter().any(|shape| matches!(&shape.shape, egui::Shape::Text(text)
            if text.galley.text().contains("02:02"))));
    }

    #[test]
    fn shader_details_height_scales_with_screen() {
        assert_eq!(shader_details_max_height(600.0, 180.0), 380.0);
        assert_eq!(shader_details_max_height(1000.0, 180.0), 780.0);
        assert_eq!(shader_details_max_height(100.0, 180.0), 0.0);
    }

    #[test]
    fn lobby_without_save_offers_default_world_and_ready() {
        let mut menu = MainMenu::new(std::env::temp_dir(), WorldConfig::default());
        menu.screen = Screen::Multiplayer;
        menu.lobby_catalog_requested = true; // avoid asynchronous filesystem work in this UI test
        menu.lobby = Some(LobbyView {
            lobby_id: "test-lobby-id".into(), running: false,
            code: "ABC123".into(),
            local_id: "owner".into(),
            owner_id: "owner".into(),
            save_name: None,
            selected_save_path: None,
            save_verified: false,
            members: vec![LobbyMember { id: "owner".into(), name: "Игрок 1".into(), ready: false, shaders: LobbyShaders::Unknown }],
        });
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 1000.0));
        let mut draw = |events| ctx.run_ui(
            egui::RawInput { screen_rect: Some(screen), events, ..Default::default() },
            |ui| { menu.draw(ui); },
        );
        draw(Vec::new()).textures_delta.clear();
        let output = draw(Vec::new());
        let texts: Vec<_> = output.shapes.iter().filter_map(|shape| match &shape.shape {
            egui::Shape::Text(text) => Some(text.galley.text()),
            _ => None,
        }).collect();
        assert!(texts.contains(&"Новый стандартный мир"), "{texts:?}");
        assert!(texts.contains(&"Создать новый стандартный мир"), "{texts:?}");
        assert!(texts.contains(&"Готов"), "{texts:?}");
        assert!(texts.contains(&"Сохранения (необязательно)"), "{texts:?}");
        assert!(texts.contains(&"Сохранений пока нет. Можно создать новую Луну."), "{texts:?}");
    }

    #[test]
    fn lobby_tutorial_checkbox_defaults_on_and_applies_immediately() {
        let mut menu = MainMenu::new(std::env::temp_dir(), WorldConfig::default());
        menu.screen = Screen::Multiplayer;
        menu.lobby_catalog_requested = true;
        menu.lobby = Some(LobbyView {
            lobby_id: "tutorial-lobby".into(), running: false,
            code: "ABC123".into(), local_id: "owner".into(), owner_id: "owner".into(),
            save_name: None, selected_save_path: None, save_verified: true,
            members: vec![LobbyMember { id: "owner".into(), name: "Host".into(), ready: true, shaders: LobbyShaders::Unknown }],
        });
        assert!(menu.lobby_tutorial_enabled);
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 1000.0));
        let mut draw = |events| {
            let mut action = None;
            let mut output = ctx.run_ui(egui::RawInput { screen_rect: Some(screen), events, ..Default::default() }, |ui| action = menu.draw(ui));
            output.textures_delta.clear();
            (output, action)
        };
        draw(vec![]);
        let (output, _) = draw(vec![]);
        let pos = output.shapes.iter().find_map(|s| match &s.shape {
            egui::Shape::Text(t) if t.galley.text() == "Обучение для новых игроков" => Some(t.pos + t.galley.size() * 0.5),
            _ => None,
        }).expect("host's tutorial checkbox is visible");
        draw(vec![egui::Event::PointerMoved(pos), egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() }]);
        let (_, action) = draw(vec![egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() }]);
        assert!(matches!(action, Some(Action::SelectLobbyNewWorld(_, false))), "checkbox invalidates preparation immediately");
        drop(draw);
        assert!(!menu.lobby_tutorial_enabled);
        menu.update_lobby(None);
        assert!(menu.lobby_tutorial_enabled);
    }

    #[test]
    fn lobby_reports_world_preparation_and_unavailable_launch() {
        let mut menu = MainMenu::new(std::env::temp_dir(), WorldConfig::default());
        menu.screen = Screen::Multiplayer;
        menu.lobby = Some(LobbyView {
            lobby_id: "test-lobby-id".into(), running: false,
            code: "ABC123".into(), local_id: "guest".into(), owner_id: "owner".into(),
            save_name: Some("Луна".into()), selected_save_path: None, save_verified: false,
            members: vec![
                LobbyMember { id: "owner".into(), name: "Хозяин".into(), ready: true, shaders: LobbyShaders::Ready },
                LobbyMember { id: "guest".into(), name: "Гость".into(), ready: false, shaders: LobbyShaders::Preparing },
            ],
        });
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(420.0, 900.0));
        let mut render = || ctx.run_ui(
            egui::RawInput { screen_rect: Some(screen), ..Default::default() },
            |ui| { menu.draw(ui); },
        );
        render().textures_delta.clear();
        let output = render();
        let texts: Vec<_> = output.shapes.iter().filter_map(|shape| match &shape.shape {
            egui::Shape::Text(text) => Some(text.galley.text()), _ => None,
        }).collect();
        assert!(texts.contains(&"Когда все будут готовы, загрузим выбранное сохранение."));
        assert!(!texts.contains(&"Исключить"));
        assert!(!texts.contains(&"Сохранения (необязательно)"));
        assert!(!texts.contains(&"Обновить список"));
        assert!(texts.contains(&"Ожидаем запуска создателем"));
        assert!(!texts.iter().any(|text| text.to_lowercase().contains("шейдер")));
        assert!(texts.contains(&"Готов"));
    }

    #[test]
    fn save_browser_loads_saved_rules_without_world_settings_controls() {
        let mut config = WorldConfig::default();
        config.rules.day_night_cycle = false;
        config.rules.day_length_s = Some(90);
        let mut menu = MainMenu::new(std::env::temp_dir(), config.clone());
        menu.screen = Screen::Saves;
        let header = serde_json::from_value(serde_json::json!({
            "version": 6, "seed": config.seed, "radius_voxels": config.radius_voxels,
            "voxel_m": vi_core::units::WORLD_VOXEL_SIZE_M, "ticks": 0, "time_s": 0.0,
            "save_id": "00000000000000000000000000000000", "name": "Moon",
            "created_unix": 0, "updated_unix": 0, "generation_version": vi_core::version::GENERATION_VERSION,
        })).unwrap();
        let entry = SaveEntry { path: "moon.sav".into(), name: "Moon".into(), config: Some(config.clone()),
            header: Some(header), error: None, legacy: false };
        menu.entries.push(entry);
        menu.selected = Some(0);
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 1000.0));
        let mut draw = |events| {
            let mut action = None;
            let mut output = ctx.run_ui(egui::RawInput { screen_rect: Some(screen), events, ..Default::default() }, |ui| action = menu.draw(ui));
            output.textures_delta.clear();
            (output, action)
        };
        draw(vec![]);
        let (output, _) = draw(vec![]);
        assert!(!output.shapes.iter().any(|s| matches!(&s.shape, egui::Shape::Text(t)
            if ["Правила загружаемого мира", "Смена дня и ночи", "Сутки, сек", "Радиус симуляции, м"].contains(&t.galley.text()))));
        let pos = output.shapes.iter().find_map(|s| match &s.shape {
            egui::Shape::Text(t) if t.galley.text() == "Загрузить выбранное" => Some(t.pos + t.galley.size() * 0.5),
            _ => None,
        }).expect("ordinary load button is visible");
        draw(vec![egui::Event::PointerMoved(pos), egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() }]);
        let (_, action) = draw(vec![egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() }]);
        let Some(Action::Load(entry)) = action else { panic!("selected world should load") };
        assert_eq!(entry.config.unwrap().rules, config.rules);
    }

    #[test]
    fn lobby_owner_draws_the_same_save_card_as_single_player() {
        let config = WorldConfig::default();
        let mut menu = MainMenu::new(std::env::temp_dir(), config.clone());
        let header = serde_json::from_str(r#"{
            "version":6,"seed":1,"radius_voxels":64,"voxel_m":0.1,"ticks":0,"time_s":7320.0,
            "save_id":"00000000000000000000000000000000","name":"Луна",
            "created_unix":0,"updated_unix":0,"playtime_ms":7320000
        }"#).unwrap();
        let entry = SaveEntry {
            path: "moon.sav".into(), name: "Луна".into(), config: Some(config),
            header: Some(header), error: None, legacy: false,
        };
        let invalid = SaveEntry {
            path: "broken.sav".into(), name: "Повреждённый мир".into(), config: None,
            header: None, error: Some("Ошибка чтения файла".into()), legacy: false,
        };
        assert!(!lobby_save_compatible(&invalid));
        menu.entries = vec![entry.clone(), invalid.clone()];
        menu.screen = Screen::Saves;

        let draw_text = |menu: &mut MainMenu| {
            let ctx = egui::Context::default();
            let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 1000.0));
            let mut draw = || ctx.run_ui(
                egui::RawInput { screen_rect: Some(screen), ..Default::default() },
                |ui| { menu.draw(ui); },
            );
            draw().textures_delta.clear();
            draw().shapes.into_iter().filter_map(|shape| match shape.shape {
                egui::Shape::Text(text) => Some(text.galley.text().to_owned()), _ => None,
            }).collect::<Vec<_>>()
        };
        let single = draw_text(&mut menu);
        let card = single.iter().find(|text| text.starts_with("Луна\n")).expect("single-player card").clone();
        assert!(card.contains("Seed ") && card.contains("радиус") && card.contains("версия") && card.contains("генерация"));
        assert!(card.contains("00000000"));
        #[cfg(debug_assertions)]
        assert!(card.contains("02:02"));
        #[cfg(not(debug_assertions))]
        assert!(card.contains("122 мин"));

        menu.screen = Screen::Multiplayer;
        menu.lobby_catalog_requested = true;
        menu.lobby_entries = vec![entry.clone(), invalid];
        menu.lobby = Some(LobbyView {
            lobby_id: "test-lobby-id".into(), running: false,
            code: "ABC123".into(), local_id: "owner".into(), owner_id: "owner".into(),
            save_name: Some(entry.name.clone()), selected_save_path: Some(entry.path.clone()),
            save_verified: false,
            members: vec![LobbyMember { id: "owner".into(), name: "Хозяин".into(), ready: false, shaders: LobbyShaders::Ready }],
        });
        let multiplayer = draw_text(&mut menu);
        assert!(multiplayer.contains(&card), "{multiplayer:?}");
        assert!(multiplayer.iter().any(|text| text.contains("Повреждённый мир")), "{multiplayer:?}");
        assert!(multiplayer.iter().any(|text| text == "Ошибка чтения файла"), "{multiplayer:?}");
        assert!(multiplayer.iter().any(|text| text == "Создать новый стандартный мир"));
    }

    #[test]
    fn shader_warmup_draws_reported_counts_at_bottom_right() {
        let warmup = ShaderWarmup::new(vi_render::PrecompileProgress::with_counts(7, 20, false));
        assert!(warmup.is_running());
        let counts = warmup.progress().unwrap();
        assert_eq!(counts, (7, 20));

        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
        let render = || ctx.run_ui(
            egui::RawInput { screen_rect: Some(screen), ..Default::default() },
            |_| ShaderWarmup::draw(&ctx, counts, &warmup.details(), true),
        );
        render().textures_delta.clear(); // Let egui measure the anchored area.
        let mut output = render();
        output.textures_delta.clear();
        assert!(output.shapes.iter().any(|shape| {
            matches!(&shape.shape, egui::Shape::Text(text)
                if text.galley.text() == "7/20" && text.pos.x > 400.0 && text.pos.y > 350.0)
        }));

        let done = ShaderWarmup::new(vi_render::PrecompileProgress::with_counts(20, 20, true));
        assert!(!done.is_running());
        assert_eq!(done.progress(), Some((20, 20)));
    }

    #[test]
    fn new_world_menu_creates_with_selected_radius() {
        let mut menu = MainMenu::new(std::env::temp_dir().join("vi-menu-radius"), WorldConfig::default());
        assert_eq!(menu.radius_voxels, 2048);
        menu.screen = Screen::New;
        menu.seed = "123".into();
        menu.new_rules = WorldRules { day_night_cycle: false, day_length_s: Some(360), simulation_radius_m: 70 };
        let ctx = egui::Context::default();
        for (requested, expected) in [(1, 2048), (4096, 4096), (20000, 16384)] {
            menu.radius_voxels = requested;
            let mut action = None;
            let mut draw = |events| ctx.run_ui(egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 720.0))),
                events,
                ..Default::default()
            }, |ui| action = menu.draw(ui));
            draw(vec![]).textures_delta.clear();
            let mut output = draw(vec![]);
            output.textures_delta.clear();
            let pos = output.shapes.iter().find_map(|shape| match &shape.shape {
                egui::Shape::Text(t) if t.galley.text() == "Создать и начать" =>
                    Some(t.pos + t.galley.size() * 0.5),
                _ => None,
            }).unwrap();
            for pressed in [true, false] {
                draw(vec![egui::Event::PointerMoved(pos), egui::Event::PointerButton {
                    pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default(),
                }]).textures_delta.clear();
            }
            let Some(Action::Create { config, .. }) = action else { panic!("missing create action") };
            assert_eq!(config.seed, 123);
            assert_eq!(config.rules, WorldRules { day_night_cycle: false, day_length_s: Some(360), simulation_radius_m: 70 });
            assert_eq!(config.radius_voxels, expected);
            assert_eq!(config.heightmap_resolution, Some(crate::worldgen::heightmap_for_radius(expected)));
        }
    }

    #[test]
    fn settings_can_be_opened_during_background_shader_compilation() {
        let mut menu = MainMenu::new(std::env::temp_dir().join("vi-menu-settings-while-shaders"), WorldConfig::default());
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 800.0));
        let mut draw = |events| {
            let mut action = None;
            let mut output = ctx.run_ui(egui::RawInput { screen_rect: Some(screen), events, ..Default::default() }, |ui| {
                action = menu.draw(ui);
            });
            output.textures_delta.clear();
            (output, action)
        };
        draw(vec![]);
        let (output, _) = draw(vec![]);
        let pos = output.shapes.iter().find_map(|shape| match &shape.shape {
            egui::Shape::Text(t) if t.galley.text() == "\u{041d}\u{0430}\u{0441}\u{0442}\u{0440}\u{043e}\u{0439}\u{043a}\u{0438}" => Some(t.pos + t.galley.size() * 0.5),
            _ => None,
        }).expect("settings button visible while compiling");
        let (_, press) = draw(vec![egui::Event::PointerMoved(pos), egui::Event::PointerButton {
            pos, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default(),
        }]);
        assert!(press.is_none());
        let (_, release) = draw(vec![egui::Event::PointerMoved(pos), egui::Event::PointerButton {
            pos, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default(),
        }]);
        assert!(matches!(release, Some(Action::Settings)));
    }

    #[test]
    fn ready_lobby_starts_with_unknown_or_failed_shader_diagnostics() {
        let mut menu = MainMenu::new(std::env::temp_dir(), WorldConfig::default());
        menu.screen = Screen::Multiplayer;
        menu.lobby = Some(LobbyView {
            lobby_id: "test-lobby-id".into(), running: false,
            code: "ABC123".into(), local_id: "owner".into(), owner_id: "owner".into(),
            save_name: Some("Moon".into()), selected_save_path: None, save_verified: true,
            members: vec![
                LobbyMember { id: "owner".into(), name: "Host".into(), ready: true, shaders: LobbyShaders::Unknown },
                LobbyMember { id: "guest".into(), name: "Guest".into(), ready: true, shaders: LobbyShaders::Failed },
            ],
        });
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1000.0, 1000.0));
        let mut draw = |events| {
            let mut action = None;
            let mut output = ctx.run_ui(egui::RawInput { screen_rect: Some(screen), events, ..Default::default() }, |ui| action = menu.draw(ui));
            output.textures_delta.clear();
            (output, action)
        };
        draw(vec![]);
        let (output, _) = draw(vec![]);
        let pos = output.shapes.iter().find_map(|s| match &s.shape {
            egui::Shape::Text(t) if t.galley.text() == "Играть" => Some(t.pos + t.galley.size() * 0.5),
            _ => None,
        }).expect("ordinary lobby play button is visible");
        assert!(!output.shapes.iter().any(|s| matches!(&s.shape, egui::Shape::Text(t) if t.galley.text().to_lowercase().contains("шейдер"))));
        draw(vec![egui::Event::PointerMoved(pos), egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() }]);
        let (_, action) = draw(vec![egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() }]);
        assert!(matches!(action, Some(Action::StartLobbyGame)));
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
        for screen in [Screen::Main, Screen::Saves, Screen::New, Screen::Multiplayer] {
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
