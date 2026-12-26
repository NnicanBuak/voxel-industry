//! Production milestones derive from durable campaign facts. Pinning a project
//! changes presentation only; work done out of order still counts.
use super::{goal_bar, goal_line, objective_credits, research_objective, Game, ResearchPin, MINT};
use egui::Color32;
use vi_core::MaterialRegistry;
use vi_machines::{research::ResearchProject, CampaignProgress, MachineKind};

const DRILL_TARGET: u64 = 1_000;
const BATCH_TARGET: u64 = 10;
const DELIVERY_TARGET: u64 = 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Site,
    Assistant,
    Gathering,
    Storage,
    Mining,
    Processing,
    Freight,
    Complete,
}

impl Stage {
    fn current(c: &CampaignProgress) -> Self {
        let p = &c.production;
        if c.building_level(MachineKind::Platform) == 0 {
            Self::Site
        } else if c.research.drone == 0 {
            Self::Assistant
        } else if c.research.suction == 0 {
            Self::Gathering
        } else if c.building_level(MachineKind::Container) == 0 {
            Self::Storage
        } else if p.drilled < DRILL_TARGET {
            Self::Mining
        } else if p.compressed < BATCH_TARGET {
            Self::Processing
        } else if p.delivered < DELIVERY_TARGET {
            Self::Freight
        } else {
            Self::Complete
        }
    }

    fn header(self) -> &'static str {
        match self {
            Self::Site => "01 / 07    РУЧНАЯ ДОБЫЧА",
            Self::Assistant => "02 / 07    ПЕРВЫЙ ПОМОЩНИК",
            Self::Gathering => "03 / 07    УСКОРЕНИЕ СБОРА",
            Self::Storage => "04 / 07    ЗАПАС СЫРЬЯ",
            Self::Mining => "05 / 07    БУРОВАЯ",
            Self::Processing => "06 / 07    ПЕРЕРАБОТКА",
            Self::Freight => "07 / 07    АВТОПОДАЧА",
            Self::Complete => "ПРОИЗВОДСТВО НАЛАЖЕНО",
        }
    }

    fn project(self) -> Option<ResearchProject> {
        use ResearchProject::{Building, Drone, DroneSuction};
        Some(match self {
            Self::Site => Building(MachineKind::Platform),
            Self::Assistant => Drone,
            Self::Gathering => DroneSuction,
            Self::Storage => Building(MachineKind::Container),
            Self::Mining => Building(MachineKind::Drill),
            Self::Processing | Self::Freight => Building(MachineKind::Compressor),
            Self::Complete => return None,
        })
    }

    fn benefit(self) -> &'static str {
        match self {
            Self::Site => {
                "Фундамент выровняет площадку для цеха и откроет исследование контейнера."
            }
            Self::Assistant => "МУЛ сразу собирает сыпучие материалы. В инвентаре [E] есть место для 500 ед.",
            Self::Gathering => "МУЛ будет чаще искать сырьё. По умолчанию разрешены все сыпучие материалы.",
            Self::Storage => {
                "Контейнер хранит добычу и отдаёт её вагонеткам. Дальше откроется буровая."
            }
            Self::Mining => "Буровая сама добывает породу под установкой.",
            Self::Processing => "Сжимайте 3 ед. сырья в блок, чтобы перевозить больше за рейс.",
            Self::Freight => "Вагонетка загрузит компрессор за вас.",
            Self::Complete => "",
        }
    }
}

fn foundation_resource_title(materials: &MaterialRegistry) -> String {
    format!("Соберите {} для фундамента", materials.display_name_for_key("regolith"))
}

/// The guided text references specific resources, not independently localized aliases.
fn resource_hint(
    stage: Stage,
    materials: &MaterialRegistry,
    rubble_carried: bool,
    rubble_allowed: bool,
    fallback: &str,
) -> String {
    let name = |key: &'static str| materials.display_name_for_key(key);
    match stage {
        Stage::Site => format!("Наберите {} лопатой [ЛКМ]. Отнесите образец к столу у посадочной площадки.", name("regolith")),
        Stage::Storage if rubble_carried => format!("Откройте МУЛа [E] и заберите {} для исследования.", name("breccia_rubble")),
        Stage::Storage if rubble_allowed => format!("Разбейте {} киркой рядом с МУЛом. Заберите у него {} [E].", name("breccia"), name("breccia_rubble")),
        Stage::Storage => format!("Откройте МУЛа [E], разрешите сбор {} и разбейте {} киркой.", name("breccia_rubble"), name("breccia")),
        Stage::Mining => format!("Разбейте {} киркой и соберите {}.", name("anorthosite"), name("anorthosite_sand")),
        Stage::Processing => format!("Разбейте {} и соберите {}.", name("ilmenite_ore"), name("ilmenite_ore_grit")),
        _ => fallback.to_owned(),
    }
}

fn meter(ui: &mut egui::Ui, label: &str, value: u64, target: u64) {
    goal_line(
        ui,
        &format!("{label}  {} / {target}", value.min(target)),
        15.,
        MINT,
    );
    goal_bar(ui, value as f32 / target as f32, MINT);
}

fn construction(ui: &mut egui::Ui, game: &Game, kind: MachineKind, title: &str, benefit: &str) {
    goal_line(ui, title, 19., Color32::WHITE);
    goal_line(ui, benefit, 14., Color32::WHITE);
    let Some(price) = game.machines.progression().building_price(kind) else {
        return;
    };
    let balance = game.machines.credits;
    goal_line(
        ui,
        &format!("Стоимость  {} кр.", objective_credits(price)),
        15.,
        MINT,
    );
    goal_bar(ui, (balance / price.max(1.)).clamp(0., 1.) as f32, MINT);
    if balance < price {
        goal_line(
            ui,
            &format!(
                "Продайте сырья ещё на {} кр.",
                objective_credits(price - balance)
            ),
            14.,
            Color32::WHITE,
        );
    } else {
        goal_line(
            ui,
            "Выберите постройку [Tab] и установите её [ЛКМ]",
            14.,
            Color32::WHITE,
        );
    }
}

pub(super) fn draw(ui: &mut egui::Ui, game: &Game, pinned: ResearchPin) {
    let machines = &game.machines;
    let c = machines.campaign();
    let stage = Stage::current(c);
    let prerequisite = stage
        .project()
        .filter(|&project| c.research_level(project) == 0);
    goal_line(
        ui,
        if pinned.is_some() {
            "ЗАКРЕПЛЕНО  /  ИССЛЕДОВАНИЕ"
        } else {
            stage.header()
        },
        12.,
        MINT,
    );
    if pinned.is_some() || prerequisite.is_some() || stage == Stage::Complete {
        let focus = pinned.or_else(|| prerequisite.map(|project| (project, 0)));
        if let Some(goal) = research_objective(game, focus) {
            let guided = pinned.is_none() && prerequisite.is_some();
            let title = if guided && stage == Stage::Site && goal.progress == 0. {
                foundation_resource_title(&game.materials)
            } else {
                goal.title.clone()
            };
            goal_line(ui, &title, 19., Color32::WHITE);
            goal_line(
                ui,
                if guided {
                    stage.benefit()
                } else {
                    &goal.effect
                },
                14.,
                Color32::WHITE,
            );
            ui.add_space(3.);
            goal_line(ui, &goal.resource, 15., MINT);
            goal_bar(ui, goal.progress, MINT);
            let hint = if guided && goal.progress == 0. {
                let rubble = game.materials.id("breccia_rubble");
                resource_hint(
                    stage,
                    &game.materials,
                    rubble.is_some_and(|id| game.tools.drone.inventory.contains_key(&id)),
                    rubble.is_some_and(|id| game.tools.drone.allowed.contains(&id)),
                    &goal.detail,
                )
            } else {
                goal.detail.clone()
            };
            goal_line(ui, &hint, 14., Color32::WHITE);
        } else {
            goal_line(ui, "Все исследования завершены", 16., MINT);
        }
        return;
    }

    let p = &c.production;
    match stage {
        Stage::Mining if !machines.has_machine(MachineKind::Drill) => {
            construction(
                ui,
                game,
                MachineKind::Drill,
                "Установите буровую",
                stage.benefit(),
            );
        }
        Stage::Mining => {
            goal_line(ui, "Добудьте породу буровой", 19., Color32::WHITE);
            meter(ui, "Добыто", p.drilled, DRILL_TARGET);
            goal_line(
                ui,
                "Заберите сырьё из буровой [E]. Оно пригодится для первой партии блоков.",
                14.,
                Color32::WHITE,
            );
        }
        Stage::Processing | Stage::Freight if !machines.has_machine(MachineKind::Compressor) => {
            construction(
                ui,
                game,
                MachineKind::Compressor,
                "Установите компрессор",
                stage.benefit(),
            );
        }
        Stage::Processing => {
            goal_line(ui, "Спрессуйте первую партию", 19., Color32::WHITE);
            meter(ui, "Готово блоков", p.compressed, BATCH_TARGET);
            goal_line(ui, "Откройте компрессор [E]. Для каждого блока загрузите 3 ед. одного вида песка или щебня.", 14., Color32::WHITE);
        }
        Stage::Freight => {
            goal_line(ui, "Наладьте подачу сырья", 19., Color32::WHITE);
            meter(ui, "Доставлено вагонеткой", p.delivered, DELIVERY_TARGET);
            let rails = machines.rails();
            let hint = if !machines.has_machine(MachineKind::Drill)
                && !machines.has_machine(MachineKind::Container)
            {
                "Постройте буровую или контейнер [Tab] для отправки сырья."
            } else if rails.sections().is_empty() || rails.turnarounds().len() < 2 {
                "Соедините выход буровой или контейнера со входом компрессора [Tab]. Поставьте развороты с двух сторон."
            } else if rails.carts().is_empty() {
                "Поставьте вагонетку на монорельс [Tab]. Она сама загрузит компрессор."
            } else {
                "Проверьте маршрут до компрессора, запас сыпучего сырья и место для готовых блоков."
            };
            goal_line(ui, hint, 14., Color32::WHITE);
        }
        _ => unreachable!("research and completion are handled above"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_machines::Reward;

    #[test]
    fn guided_objectives_use_the_same_resource_labels_as_inventory() {
        let materials = MaterialRegistry::from_ron_str(include_str!("../../../../assets/materials.ron")).unwrap();
        assert_eq!(foundation_resource_title(&materials), "Соберите Regolith sand для фундамента");
        assert!(resource_hint(Stage::Site, &materials, false, false, "").contains("Regolith sand"));
        assert!(resource_hint(Stage::Storage, &materials, true, false, "").contains("Breccia rubble"));
        for allowed in [false, true] {
            let hint = resource_hint(Stage::Storage, &materials, false, allowed, "");
            assert!(hint.contains("Breccia rubble"));
            assert!(hint.contains("Разбейте Breccia") || hint.contains("разбейте Breccia"));
            assert!(hint.contains("МУЛ"));
        }
        assert_eq!(resource_hint(Stage::Mining, &materials, false, false, ""), "Разбейте Anorthosite киркой и соберите Anorthosite sand.");
        assert_eq!(resource_hint(Stage::Processing, &materials, false, false, ""), "Разбейте Ilmenite ore и соберите Ilmenite ore grit.");
        assert_eq!(resource_hint(Stage::Assistant, &materials, false, false, "Откройте стол исследований [E]"), "Откройте стол исследований [E]");
    }

    #[test]
    fn production_path_is_researchable_and_requires_real_output() {
        let materials =
            MaterialRegistry::from_ron_str(include_str!("../../../../assets/materials.ron"))
                .unwrap();
        let mut c = CampaignProgress::default();
        for stage in [
            Stage::Site,
            Stage::Assistant,
            Stage::Gathering,
            Stage::Storage,
            Stage::Mining,
            Stage::Processing,
        ] {
            assert_eq!(Stage::current(&c), stage);
            let project = stage.project().unwrap();
            let (name, count) = c.research_cost(project).unwrap();
            let id = materials.require(name).unwrap();
            if count > 0 && !c.research.analyzed.iter().any(|known| known == name) {
                c.research.analyzed.push(name.into());
            }
            c.research_purchase(
                project,
                &mut [(id, count)].into_iter().collect(),
                &materials,
            )
            .unwrap();
            match stage {
                Stage::Mining => {
                    c.production.drilled = DRILL_TARGET - 1;
                    assert_eq!(Stage::current(&c), stage);
                    c.production.drilled += 1;
                }
                Stage::Processing => {
                    c.production.compressed = BATCH_TARGET - 1;
                    assert_eq!(Stage::current(&c), stage);
                    c.production.compressed += 1;
                }
                _ => {}
            }
        }
        c.production.delivered = DELIVERY_TARGET - 1;
        assert_eq!(Stage::current(&c), Stage::Freight);
        c.production.delivered += 1;
        assert_eq!(Stage::current(&c), Stage::Complete);
    }

    #[test]
    fn prior_work_survives_research_detours_and_consumption() {
        let mut c = CampaignProgress::default();
        for kind in [
            MachineKind::Platform,
            MachineKind::Container,
            MachineKind::Drill,
            MachineKind::Compressor,
        ] {
            c.grant(Reward::Building(kind));
        }
        c.research.drone = 1;
        c.research.suction = 1;
        c.production.delivered = DELIVERY_TARGET;
        c.production.compressed = BATCH_TARGET;
        assert_eq!(Stage::current(&c), Stage::Mining);
        c.production.drilled = DRILL_TARGET;
        c.grant(Reward::Building(MachineKind::Drill));
        c.record_credits(800.);
        assert_eq!(Stage::current(&c), Stage::Complete);
    }
}
