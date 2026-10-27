use std::collections::{BTreeMap, VecDeque};

use egui::{Align2, Color32, RichText};
use vi_core::{MaterialId, MaterialRegistry};
use vi_machines::{RocketPhase, RocketStatus};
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
    pub show_help: bool,
    message: Option<(String, f32)>,
    /// Rocket flights seen so far; a new one announces the payment.
    rocket_flights: Option<u32>,
}

/// Actions requested by clicking HUD widgets.
#[derive(Default)]
pub struct HudActions {
    pub select_tool: Option<Tool>,
    /// Toggle the world generator panel.
    pub world_generator: bool,
}

impl HudState {
    pub fn new() -> Self {
        Self {
            fps: 0.0,
            tps: 0.0,
            show_help: true,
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

/// Gravity, mass and spin of the moon; gets loud as the moon dies.
/// Rocket line of the cargo panel.
fn rocket_panel(ui: &mut egui::Ui, rocket: &RocketStatus) {
    let text = match rocket.phase {
        RocketPhase::Loading => format!("Rocket: {:.0} / {:.0} kg", rocket.loaded_kg, rocket.quota_kg),
        RocketPhase::Closing => "Rocket: quota loaded, closing bays".to_string(),
        RocketPhase::Countdown => format!("Rocket: lift-off in {:.0} s", rocket.seconds_left.ceil()),
        RocketPhase::Flight => format!("Rocket away: back in {:.0} s", rocket.seconds_left.ceil()),
        RocketPhase::Opening => "Rocket: landed, opening bays".to_string(),
    };
    ui.label(RichText::new(text).strong());
    if matches!(rocket.phase, RocketPhase::Loading | RocketPhase::Closing) {
        let fill = (rocket.loaded_kg / rocket.quota_kg.max(1.0)).clamp(0.0, 1.0) as f32;
        ui.add(egui::ProgressBar::new(fill).text(format!("worth {:.0} cr", rocket.value)));
    }
}

/// Screen point (points) of a world point and its distance along the view, metres; `None`
/// behind the camera.
fn project(ctx: &egui::Context, camera: &vi_render::Camera, p: glam::Vec3) -> Option<(egui::Pos2, f32)> {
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
    let rect = egui::Rect::from_center_size(center, egui::vec2(width, 112.0 * k));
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
        painter.line_segment([egui::pos2(rect.left() + 2.0, y), egui::pos2(rect.right() - 2.0, y)], egui::Stroke::new(1.0, holo(0.06)));
        y += 4.0 * k.max(0.75);
    }
    let text = |pos: egui::Pos2, s: String, size: f32, alpha: f32| {
        painter.text(pos, Align2::CENTER_CENTER, s, egui::FontId::proportional(size * k), holo(alpha));
    };
    text(egui::pos2(center.x, rect.top() + 16.0 * k), "CARGO QUOTA".into(), 13.0, 0.8);
    let label = match rocket.phase {
        RocketPhase::Opening => format!("NEW: {:.0} kg", rocket.quota_kg),
        _ => format!("{:.0} / {:.0} kg", rocket.loaded_kg, rocket.quota_kg),
    };
    text(egui::pos2(center.x, rect.top() + 42.0 * k), label, 24.0, 1.0);
    let bar = egui::Rect::from_min_size(
        egui::pos2(rect.left() + 16.0 * k, rect.top() + 64.0 * k),
        egui::vec2(width - 32.0 * k, 12.0 * k),
    );
    let fill = (rocket.loaded_kg / rocket.quota_kg.max(1.0)).clamp(0.0, 1.0) as f32;
    painter.rect_stroke(bar, 2.0 * k, egui::Stroke::new(1.0, holo(0.8)), egui::StrokeKind::Inside);
    painter.rect_filled(
        egui::Rect::from_min_size(bar.min, egui::vec2(bar.width() * fill, bar.height())),
        2.0 * k,
        holo(0.55),
    );
    text(
        egui::pos2(center.x, rect.top() + 94.0 * k),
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
    if moon.shipped_tonnes > 0.0 {
        ui.label(format!(
            "Mass shipped off-world: {:.0} t",
            moon.shipped_tonnes
        ));
    }
    let lock = if (moon.spin_ratio - 1.0).abs() < 1e-3 {
        "locked to Earth".to_string()
    } else {
        format!("{:.3}× orbital rate", moon.spin_ratio)
    };
    ui.label(format!(
        "Spin period: {:.2} days per turn ({lock})",
        moon.spin_period_days
    ));
    if moon.tilt_deg > 0.1 {
        ui.label(format!("Gravity tilt: {:.1}°", moon.tilt_deg));
    }
    if moon.generators > 0 {
        ui.label(format!("Gravity generators: {}", moon.generators));
    }
    if moon.grains > 0 {
        ui.label(format!("Grains in flight: {}", moon.grains));
    }
}

fn frametime_graph(ui: &mut egui::Ui, history_ms: &VecDeque<f32>) {
    ui.label(RichText::new("Frame time history · 0–50 ms · 120 frames").strong());
    let (rect, _) = ui.allocate_exact_size(egui::vec2(280.0, 76.0), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 2.0, Color32::from_gray(24));
    let threshold_y = rect.bottom() - (16.67 / FRAMETIME_GRAPH_MS) * rect.height();
    painter.line_segment(
        [
            egui::pos2(rect.left(), threshold_y),
            egui::pos2(rect.right(), threshold_y),
        ],
        egui::Stroke::new(1.0, Color32::from_rgb(100, 110, 85)),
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
        egui::Stroke::new(1.5, Color32::from_rgb(110, 195, 255)),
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
    let mut actions = HudActions::default();
    let materials = game.materials.clone();

    if show_debug {
        egui::Window::new("debug [F3]")
            .title_bar(false)
            .resizable(false)
            .anchor(Align2::LEFT_TOP, [10.0, 10.0])
            .default_width(300.0)
            .show(ctx, |ui| {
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
                ui.label(RichText::new("Rendering").strong());
                ui.label(format!("VSync: {}", if game.graphics.vsync { "on" } else { "off" }));
                if !game.graphics.vsync {
                    ui.label(if game.graphics.fps_limit == 0 {
                        "Frame limit: off".to_string()
                    } else {
                        format!("Frame limit: {} FPS", game.graphics.fps_limit)
                    });
                }
                ui.label(format!("Render scale: {:.0}%", game.graphics.render_scale * 100.0));
                ui.label(format!("Shadows: {}", crate::graphics::shadow_name(game.graphics.shadows)));
                let progressive = match game.graphics.progressive {
                    vi_render::PROGRESSIVE_SAMPLES => "samples (full resolution, accumulated)",
                    2 => "2x2 (one pixel per block per frame)",
                    4 => "4x4 (one pixel per block per frame)",
                    _ => "off (all pixels every frame)",
                };
                ui.label(format!("Progressive rendering: {progressive}"));
                if game.graphics.progressive > 1 {
                    ui.label(format!(
                        "Still view converges in: {} frames",
                        game.graphics.progressive * game.graphics.progressive
                    ));
                }
                ui.label(format!(
                    "Ray cost view: {}",
                    if game.graphics.ray_cost { "on" } else { "off" }
                ));
                if game.graphics.ray_cost {
                    ui.label("Green: exact voxels; blue: far field; red: missed");
                    ui.label("Brighter pixels: more traversal steps");
                }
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
                if let Some(text) = generating {
                    ui.label(
                        RichText::new(format!("Loading: {text}"))
                            .color(Color32::from_rgb(150, 220, 150)),
                    );
                }
                moon_lines(ui, &game.moon_report());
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
            ui.label(format!(
                "Backpack {}/{}",
                game.tools.backpack_total(),
                game.tools.backpack_capacity()
            ));
            cargo_list(
                ui,
                &materials,
                &game.tools.backpack,
                if game.tools.pours() { game.tools.selected_material() } else { None },
            );
            if let Some(rocket) = game.machines.rocket() {
                ui.separator();
                rocket_panel(ui, &rocket);
                if rocket.phase == RocketPhase::Loading || rocket.phase == RocketPhase::Closing {
                    cargo_list(ui, &materials, &game.machines.rocket_contents(), None);
                }
            }
        });

    egui::Area::new(egui::Id::new("toolbar")).anchor(Align2::CENTER_BOTTOM, [0.0, -12.0]).show(ctx, |ui| {
        egui::Frame::popup(ui.style()).show(ui, |ui| {
            ui.horizontal(|ui| {
                let menu = if game.tools.build_menu { "Build [Tab]" } else { "Tools [Tab]" };
                ui.label(RichText::new(menu).strong());
                for (i, &tool) in Tool::bar(game.tools.build_menu).iter().enumerate() {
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
                Tool::Shovel => format!(
                    "Hold LMB: scoop loose matter   Hold RMB: pour the selected resource   Shift+wheel: choose resource   {:.0}% full",
                    game.tools.backpack_fill() * 100.0
                ),
                Tool::Vacuum => format!(
                    "Hold LMB: suck loose matter   Hold RMB: blow out the selected resource   Shift+wheel: choose resource   {:.0}% full",
                    game.tools.backpack_fill() * 100.0
                ),
                Tool::Asteroid => format!("ЛКМ: запустить астероид — энергия удара ×10 динамита; в полёте: {}", game.tools.asteroids.len()),
                Tool::Dynamite => format!(
                    "LMB: throw a stick (blasts rock up to basalt after the fuse)   burning: {}",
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
                        "Rotate: Q/E or Left/Right yaw {:.0}°   Shift+Q/E or Up/Down pitch {:.0}°   Ctrl+wheel roll {:.0}°   Shift+arrows: 5° steps (90° beside a grid)   G: reset",
                        r.x, r.y, r.z
                    ))
                    .weak(),
                );
            }
        });
    });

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
            (text, plan.grid_aligned)
        });
        if let Some((text, grid_aligned)) = readout {
            egui::Area::new(egui::Id::new("build_size"))
                .anchor(Align2::CENTER_CENTER, [0.0, 28.0])
                .show(ctx, |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.label(RichText::new(text).strong().color(Color32::WHITE));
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
                    "Rocket is back: +{:.0} cr for the cargo. Next quota {:.0} kg",
                    rocket.last_payment, rocket.quota_kg
                ),
                game.time,
            );
        }
        hud.rocket_flights = Some(rocket.flights);
        rocket_hologram(ctx, game, &rocket);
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

    if hud.show_help {
        egui::Window::new("help")
            .title_bar(false)
            .resizable(false)
            .anchor(Align2::LEFT_BOTTOM, [10.0, -10.0])
            .show(ctx, |ui| {
                ui.label(RichText::new("Controls").strong());
                for line in [
                    "Esc: graphics settings / resume   Click: recapture mouse",
                    "WASD move, Space jump, Shift sprint",
                    "Build menu (Tab): hold F to select blocks on the starting grid; release to remove   F7: fly (Space/Ctrl up/down; far out W/S/A/D orbit the moon)",
                    "Tab: tools / build menu   Wheel or 1-9: switch slot   Ctrl+wheel: elevator height / roll",
                    "Vacuum/Shovel: LMB suck, RMB blow out, Shift+wheel picks the resource   Hammer: LMB dig   Dynamite: LMB throw   6: астероид (ЛКМ)",
                    "Build rotation: arrows, Q/E yaw, Shift+Q/E pitch, Ctrl+wheel roll (Shift+arrows: fine; 90° beside a grid), G reset",
                    "Rocket: fill its bays by belt or by blowing sand in; it flies the quota off and pays on return   P: pause sim",
                    "M: test, ship 5% of the moon's mass   N: test, launch the rocket now",
                    "F3: toggle debug menu and active sim chunks   H: hide help",
                    "Graphics settings: Esc   F1: show/hide body and arms   F11: fullscreen",
                ] {
                    ui.label(line);
                }
                if ui.button("World generator [F2]").clicked() {
                    actions.world_generator = true;
                }
                ui.label(
                    RichText::new(
                        "Deeper rock is denser, harder and pricier.\nThe core is cheese.",
                    )
                    .weak(),
                );
            });
    }

    if !grabbed {
        egui::Area::new(egui::Id::new("grab"))
            .anchor(Align2::CENTER_CENTER, [0.0, 40.0])
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("Click to play")
                        .size(20.0)
                        .color(Color32::WHITE),
                );
            });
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
        let stroke = egui::Stroke::new(1.5, Color32::from_white_alpha(220));
        painter.line_segment([c - egui::vec2(8.0, 0.0), c + egui::vec2(8.0, 0.0)], stroke);
        painter.line_segment([c - egui::vec2(0.0, 8.0), c + egui::vec2(0.0, 8.0)], stroke);
    }

    actions
}
