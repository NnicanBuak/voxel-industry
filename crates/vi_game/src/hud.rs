use std::collections::BTreeMap;

use egui::{Align2, Color32, RichText};
use vi_core::{MaterialId, MaterialRegistry};
use vi_render::UploadStats;

use crate::game::{Game, MoonReport};
use crate::tools::Tool;

const MESSAGE_SECONDS: f32 = 3.5;

/// UI-only state.
pub struct HudState {
    pub fps: f32,
    /// Measured simulation ticks per second.
    pub tps: f32,
    pub show_help: bool,
    message: Option<(String, f32)>,
}

/// Actions requested by clicking HUD widgets.
#[derive(Default)]
pub struct HudActions {
    pub sell: bool,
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
            ui.label(format!("{} ×{n}", mat.display_name));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("{value:.0} cr")).weak());
            });
        });
    }
    total
}

/// Gravity, mass and spin of the moon; gets loud as the moon dies.
fn moon_lines(ui: &mut egui::Ui, moon: &MoonReport) {
    let weak = moon.gravity_fraction < 0.5;
    let gravity = format!(
        "Gravity {:.2} m/s² ({:.0}%)",
        moon.gravity,
        moon.gravity_fraction * 100.0
    );
    ui.label(if weak {
        RichText::new(gravity).color(Color32::from_rgb(255, 190, 90))
    } else {
        RichText::new(gravity)
    });
    let mut line = format!("Moon mass {:.4}%", moon.mass_fraction * 100.0);
    if moon.shipped_tonnes > 0.0 {
        line += &format!("   shipped {:.0} t", moon.shipped_tonnes);
    }
    ui.label(line);
    let lock = if (moon.spin_ratio - 1.0).abs() < 1e-3 {
        "locked to Earth".to_string()
    } else {
        format!("{:.3}× orbital rate", moon.spin_ratio)
    };
    ui.label(format!(
        "Spin {:.2} d per turn, {lock}",
        moon.spin_period_days
    ));
    if moon.tilt_deg > 0.1 {
        ui.label(format!(
            "Gravity leans {:.1}° off the centre",
            moon.tilt_deg
        ));
    }
    if moon.generators > 0 || moon.grains > 0 {
        ui.label(
            RichText::new(format!(
                "{} gravity generators   {} grains in flight",
                moon.generators, moon.grains
            ))
            .weak(),
        );
    }
}

pub fn draw(
    ctx: &egui::Context,
    game: &Game,
    hud: &mut HudState,
    upload: UploadStats,
    grabbed: bool,
    generating: Option<&str>,
) -> HudActions {
    let mut actions = HudActions::default();
    let materials = game.materials.clone();

    egui::Window::new("status")
        .title_bar(false)
        .resizable(false)
        .anchor(Align2::LEFT_TOP, [10.0, 10.0])
        .default_width(300.0)
        .show(ctx, |ui| {
            ui.label(RichText::new("VOXEL INDUSTRY").strong());
            ui.label(format!(
                "{:.0} FPS ({:.0}% res)   {:.0}/{:.0} TPS   sim {:.2} ms   active chunks {}   deferred {}",
                hud.fps,
                game.render_scale * 100.0,
                hud.tps,
                crate::game::SIM_HZ,
                game.sim.stats.tick_ms,
                game.sim.stats.active_bricks,
                game.sim.stats.deferred_bricks
            ));
            ui.label(format!(
                "GPU chunks {}/{}   uploads {} regions / {} chunks",
                upload.bricks_in_use, upload.brick_capacity, upload.chunks, upload.bricks
            ));
            let depth = game.depth_m(game.player.feet);
            let mode = if game.player.noclip {
                "fly"
            } else if game.player.grounded {
                "walk"
            } else {
                "air"
            };
            if depth > 0.5 {
                ui.label(format!("Depth {depth:.1} m   [{mode}]"));
            } else {
                let limit_m = (game.world.boundary_radius() - game.world.radius()) * vi_core::units::WORLD_VOXEL_SIZE_M;
                if -depth > limit_m * 0.5 {
                    ui.label(format!("Altitude {:.1} m / {limit_m:.0} m max   [{mode}]", -depth));
                } else {
                    ui.label(format!("Altitude {:.1} m   [{mode}]", -depth));
                }
            }
            if game.paused {
                ui.label(RichText::new("SIMULATION PAUSED [P]").color(Color32::YELLOW));
            }
            if let Some(text) = generating {
                ui.label(RichText::new(text).color(Color32::from_rgb(150, 220, 150)));
            }
            moon_lines(ui, &game.moon_report());
            ui.separator();
            match game.target {
                Some(hit) => {
                    let mat = materials.get(hit.material);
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
                }
                None => {
                    ui.label(RichText::new("nothing in reach").weak());
                }
            }
        });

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
            let backpack = cargo_list(ui, &materials, &game.tools.backpack);
            ui.separator();
            ui.label(format!(
                "Hoppers ({} machines built)",
                game.machines.count()
            ));
            let hoppers = cargo_list(ui, &materials, &game.machines.hopper_contents());
            ui.separator();
            let label = format!("Sell all  +{:.0} cr  [V]", backpack + hoppers);
            if ui
                .add_enabled(backpack + hoppers > 0.0, egui::Button::new(label))
                .clicked()
            {
                actions.sell = true;
            }
        });

    egui::Area::new(egui::Id::new("toolbar")).anchor(Align2::CENTER_BOTTOM, [0.0, -12.0]).show(ctx, |ui| {
        egui::Frame::popup(ui.style()).show(ui, |ui| {
            ui.horizontal(|ui| {
                for (i, &tool) in Tool::HOTBAR.iter().enumerate() {
                    let key = i + 1;
                    let text = format!("{key} {}", tool.label());
                    if ui.add(egui::Button::new(text).selected(game.tools.tool == tool)).clicked() {
                        actions.select_tool = Some(tool);
                    }
                }
            });
            let hint = match game.tools.tool {
                Tool::Empty => "Hands are empty: press a slot key to take a tool".to_string(),
                Tool::HandDrill => "LMB: break rock into rubble".to_string(),
                Tool::Vacuum => format!(
                    "Hold LMB: suck loose matter   Hold RMB: blow the backpack out   {:.0}% full",
                    game.tools.backpack_fill() * 100.0
                ),
                Tool::Dynamite => format!(
                    "LMB: throw a stick (blasts rock up to basalt after the fuse)   burning: {}",
                    game.tools.dynamites.len()
                ),
                Tool::Build(vi_machines::MachineKind::Conveyor) => {
                    "Hold LMB and drag: a row of belts running the way you drag   RMB on a belt side: open/close its wall".to_string()
                }
                Tool::Build(vi_machines::MachineKind::Elevator) => format!(
                    "Drag up: an elevator that tall   click: {:.1} m (Ctrl+wheel)   feed its foot, it throws out over the front",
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
            ui.label(RichText::new("F: remove the aimed building").weak());
            if matches!(game.tools.tool, Tool::Build(_)) {
                ui.label(RichText::new("Start freely; drag beside a block to align the whole row to its grid").weak());
                let r = game.tools.adjust_degrees();
                ui.label(
                    RichText::new(format!(
                        "Rotate: Ctrl+wheel or Left/Right yaw {:.0}°   Up/Down pitch {:.0}°   Q/E roll {:.0}°   Shift: 5° steps   G: reset",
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
                _ if blocks > 1 => format!("{} x {blocks}   (release to build)", kind.display_name()),
                vi_machines::MachineKind::Elevator => format!("Elevator {:.1} m   (Ctrl + wheel ±0.5 m)", game.tools.elevator_height_m),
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
                    "Window focus: capture mouse   Esc: release   Click: recapture",
                    "WASD move, Space jump, Shift sprint",
                    "F: remove the aimed building   F7: fly (Space/Ctrl up/down; far out W/S/A/D orbit the moon)",
                    "Wheel or 1-0: switch tool   Ctrl+wheel: elevator height / yaw",
                    "Vacuum: LMB suck, RMB blow out   Dynamite: LMB throw",
                    "Build rotation: arrows, Q/E (Shift: fine), G reset",
                    "V: sell all   P: pause sim",
                    "M: test, ship 5% of the moon's mass",
                    "F3: show active sim regions   H: hide help",
                    "F1: toggle player model   F4: render resolution   F11: fullscreen",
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

    // Crosshair.
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("crosshair"),
    ));
    let c = ctx.screen_rect().center();
    let stroke = egui::Stroke::new(1.5, Color32::from_white_alpha(220));
    painter.line_segment([c - egui::vec2(8.0, 0.0), c + egui::vec2(8.0, 0.0)], stroke);
    painter.line_segment([c - egui::vec2(0.0, 8.0), c + egui::vec2(0.0, 8.0)], stroke);

    actions
}
