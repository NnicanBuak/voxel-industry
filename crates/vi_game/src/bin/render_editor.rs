//! Isolated preview. Only visual entities and camera input live on the frame clock.
#[path = "../bevy_render/mod.rs"]
mod bevy_render;
use bevy::{
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    input::mouse::AccumulatedMouseMotion,
    prelude::*,
    window::WindowResolution,
};
use bevy_egui::{EguiContexts, EguiPlugin, EguiPrimaryContextPass, egui};
use bevy_render::{VoxelFrame, VoxelRenderPlugin, VoxelRenderReport, VoxelWorldRes};
use std::sync::Arc;
use vi_physics::{Player, PlayerInput};
use vi_render::{ModelAsset, ModelInstance, RenderMode, ShadowMode};

#[derive(Component)]
struct Pilot(Player);
#[derive(Component)]
struct Prop {
    name: &'static str,
    model: ModelInstance,
    animation_started_at: f64,
    anchor: Vec3,
    up: Vec3,
    yaw: f32,
    lift: f32,
    scale: f32,
    height: f32,
    offset: Vec3,
}
#[derive(Resource, Default)]
struct Selection(Option<Entity>, String);
#[derive(Resource, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
struct Look {
    space_haze: f32,
    lunar_tint: f32,
    mode: RenderMode,
    shadows: ShadowMode,
    scale: f32,
    gi: bool,
    reflections: bool,
    shafts: bool,
    taa: bool,
    fog: [f32; 3],
    density: f32,
    bloom: f32,
    saturation: f32,
    exposure: f32,
    sun: f32,
    angle: f32,
    cost: bool,
}
impl Default for Look {
    fn default() -> Self {
        Self {
            mode: RenderMode::Standard,
            shadows: ShadowMode::Off,
            scale: 0.75,
            space_haze: 1.0,
            lunar_tint: 0.85,
            gi: false,
            reflections: false,
            shafts: false,
            taa: true,
            fog: [0.6, 0.66, 0.86],
            density: 0.016,
            bloom: 0.,
            saturation: 1.,
            exposure: 1.,
            sun: 1.2,
            angle: 50.,
            cost: false,
        }
    }
}
impl Look {
    fn apply(self, r: &mut vi_render::VoxelRenderer) {
        r.render_mode = self.mode;
        r.shadows = self.shadows;
        r.render_scale = self.scale;
        r.gi = self.gi;
        r.reflections = self.reflections;
        r.light_shafts = self.shafts;
        r.taa = self.taa;
        r.fog_color = self.fog;
        r.fog_density = self.density;
        r.space_haze = self.space_haze;
        r.lunar_tint = self.lunar_tint;
        r.bloom_strength = self.bloom;
        r.saturation = self.saturation;
        r.ray_cost = self.cost;
    }
}
fn camera(world: &vi_world::VoxelWorld, altitude: f32, pitch: f32) -> Player {
    let mut p = Player::new(
        world.center() + Vec3::Y * (world.radius() + altitude),
        Vec3::NEG_Z,
        Default::default(),
    );
    p.pitch = pitch;
    p.noclip = true;
    p.config.fly_speed = 4.;
    p
}
fn main() -> AppExit {
    use bevy::render::{
        RenderPlugin,
        settings::{Backends, RenderCreation, WgpuSettings},
    };
    let world = vi_world::test_util::moon_world(160);
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(RenderPlugin {
                render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                    backends: Some(Backends::VULKAN | Backends::METAL),
                    ..default()
                })),
                ..default()
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Voxel Industry • Свет и материалы".into(),
                    resolution: WindowResolution::new(1280, 720),
                    ..default()
                }),
                ..default()
            })
            .disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>(),
    )
    .add_plugins((
        VoxelRenderPlugin {
            overlay: true,
            ..default()
        },
        EguiPlugin::default(),
    ))
    .insert_resource(VoxelWorldRes(world))
    .init_resource::<Look>()
    .init_resource::<Selection>()
    .add_systems(
        Startup,
        |mut commands: Commands, world: Res<VoxelWorldRes>| {
            commands.spawn((
                Camera3d::default(),
                Tonemapping::None,
                DebandDither::Disabled,
                Msaa::Off,
                Pilot(camera(&world.0, 28., -0.85)),
            ));
        },
    )
    .insert_resource(Timing {
        limit: std::env::args()
            .skip_while(|a| a != "--frames")
            .nth(1)
            .and_then(|a| a.parse().ok()),
        ..default()
    })
    .add_systems(Update, (fly, measure))
    .add_systems(EguiPrimaryContextPass, panel)
    .add_systems(Last, extract);
    app.run()
}
fn fly(
    mut pilot: Single<&mut Pilot>,
    world: Res<VoxelWorldRes>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    time: Res<Time>,
) {
    let axis = |a, b| keys.pressed(a) as i32 as f32 - keys.pressed(b) as i32 as f32;
    use KeyCode::*;
    let input = PlayerInput {
        forward: axis(KeyW, KeyS),
        right: axis(KeyD, KeyA),
        up: axis(KeyE, KeyQ),
        sprint: keys.pressed(ShiftLeft),
        look: if mouse.pressed(MouseButton::Right) {
            motion.delta * 0.003
        } else {
            Vec2::ZERO
        },
        ..default()
    };
    pilot
        .0
        .update(&world.0, &input, time.delta_secs().min(0.05));
}
fn extract(
    pilot: Single<&Pilot>,
    world: Res<VoxelWorldRes>,
    look: Res<Look>,
    mut last: Local<Option<Look>>,
    mut frame: ResMut<VoxelFrame>,
    props: Query<&Prop>,
    time: Res<Time>,
) {
    let p = &pilot.0;
    frame.camera.position = p.eye(&world.0);
    frame.camera.forward = p.view_dir(&world.0);
    frame.camera.up = p.up(&world.0);
    frame.scene.time = time.elapsed_secs();
    if *last != Some(*look) {
        let l = *look;
        *last = Some(l);
        frame.scene.sun_intensity = l.sun;
        frame.scene.exposure = l.exposure;
        let (y, x) = l.angle.to_radians().sin_cos();
        frame.scene.sun_dir = Vec3::new(x, y, 0.25).normalize();
        // The editor is the sole command writer. Coalesce slider changes during warmup.
        frame.commands.clear();
        frame.commands.push(Box::new(move |r| l.apply(r)));
    }
    frame.models.clear();
    for prop in &props {
        let mut m = prop.model.clone();
        if m.animation.is_some() {
            m.time = (time.elapsed_secs_f64() - prop.animation_started_at).max(0.0) as f32;
            m.looping = true;
        }
        let rot = Quat::from_rotation_arc(Vec3::Y, prop.up)
            * Quat::from_rotation_y(prop.yaw.to_radians());
        m.transform = Mat4::from_scale_rotation_translation(
            Vec3::splat(prop.height * prop.scale),
            rot,
            prop.anchor + prop.up * prop.lift,
        ) * Mat4::from_translation(-prop.offset);
        frame.models.push(m);
    }
}
const MODELS: &[(&str, &str, f32)] = &[
    ("Буровая установка", "drill", 104.),
    ("Тоннельная дрель", "tunnel_drill", 30.),
    ("Экскаватор", "excavator", 77.),
    ("Дробитель", "crusher", 15.),
    ("Собиратель", "collector", 30.),
    ("Транспортёр", "transporter", 30.),
    ("Дрон", "drone", 8.),
    ("Игрок", "human", 18.),
    ("Ракета", "rocket", 65.),
    ("Компрессор", "compressor", 20.),
    ("Панель", "solar_panel", 16.),
];
fn place(
    world: &vi_world::VoxelWorld,
    p: &Player,
    index: usize,
    cache: &mut [Option<Arc<ModelAsset>>],
) -> anyhow::Result<Prop> {
    let (name, file, h) = MODELS[index];
    let hit = vi_world::raycast(world, p.eye(world), p.view_dir(world), 800.)
        .ok_or_else(|| anyhow::anyhow!("Наведите центр экрана на грунт"))?;
    if cache[index].is_none() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/models")
            .join(format!("{file}.glb"));
        cache[index] = Some(Arc::new(ModelAsset::load(path)?));
    }
    let asset = cache[index].as_ref().unwrap().clone();
    // The excavator's cable has a skin: its untransformed mesh sits far above the boom.
    let mut points = asset.posed_points(None, 0.0, false, None).into_iter();
    let first = points.next().ok_or_else(|| anyhow::anyhow!("Нет геометрии"))?;
    let (min, max) = points.fold((first, first), |(min, max), p| (min.min(p), max.max(p)));
    let center = if file == "excavator" { Vec3::ZERO } else { (max + min) * 0.5 };
    let model = ModelInstance {
        asset,
        transform: Mat4::IDENTITY,
        animation: None,
        time: 0.,
        looping: false,
        shadow_only: false,
        layer: vi_render::ModelLayer::World,
        build: None,
        pose_tweak: None,
    };
    Ok(Prop {
        name,
        model,
        animation_started_at: 0.0,
        anchor: hit.point,
        up: (hit.point - world.center()).normalize(),
        yaw: 0.,
        lift: 0.,
        scale: 1.,
        height: h / (max.y - min.y).max(0.001),
        offset: Vec3::new(center.x, min.y, center.z),
    })
}

fn preset(l: &mut Look, save: bool) -> anyhow::Result<()> {
    let path = vi_core::assets::user_data_dir()?.join("render-preview.ron");
    if save {
        std::fs::write(path, ron::to_string(l)?)?;
    } else {
        let next: Look = ron::from_str(&std::fs::read_to_string(path)?)?;
        anyhow::ensure!(
            next.valid(),
            "Параметры пресета выходят за допустимые пределы"
        );
        *l = next;
    }
    Ok(())
}
impl Look {
    fn valid(&self) -> bool {
        (0.25..=1.0).contains(&self.scale)
            && (0.0..=2.0).contains(&self.space_haze)
            && (0.0..=1.0).contains(&self.lunar_tint)
            && self.fog.iter().all(|c| (0.0..=1.0).contains(c))
            && (0.0..=0.25).contains(&self.density)
            && (0.0..=1.0).contains(&self.bloom)
            && (0.5..=1.5).contains(&self.saturation)
            && (0.05..=3.0).contains(&self.exposure)
            && (0.0..=4.0).contains(&self.sun)
            && (-90.0..=180.0).contains(&self.angle)
    }
}
fn panel(
    mut contexts: EguiContexts,
    mut l: ResMut<Look>,
    mut pilot: Single<&mut Pilot>,
    world: Res<VoxelWorldRes>,
    mut commands: Commands,
    mut selection: ResMut<Selection>,
    mut props: Query<(Entity, &mut Prop)>,
    mut cache: Local<[Option<Arc<ModelAsset>>; MODELS.len()]>,
    report: Res<VoxelRenderReport>,
    timing: Res<Timing>,
    time: Res<Time>,
) -> Result {
    let ctx = contexts.ctx_mut()?;
    ctx.debug_painter().circle_stroke(
        ctx.content_rect().center(),
        4.,
        egui::Stroke::new(1.5, egui::Color32::WHITE),
    );
    egui::Window::new("Мастерская рендера")
        .default_width(300.)
        .vscroll(true)
        .show(ctx, |ui| {
            ui.strong(&timing.label);
            ui.label("ПКМ · обзор     WASD · полёт     Q/E · высота");
            ui.horizontal(|ui| {
                for (name, h, p) in [
                    ("Грунт", 6., -0.45),
                    ("Сверху", 65., -1.54),
                    ("Орбита", 180., -1.35),
                ] {
                    if ui.button(name).clicked() {
                        pilot.0 = camera(&world.0, h, p);
                    }
                }
            });
            ui.separator();
            ui.horizontal(|ui| {
                ui.selectable_value(&mut l.mode, RenderMode::Standard, "Обычный");
                ui.selectable_value(&mut l.mode, RenderMode::Rt, "Аппаратный RT");
                ui.checkbox(&mut l.cost, "Цена лучей");
            });
            if l.mode == RenderMode::Rt && !report.rt.as_ref().is_some_and(|rt| rt.active) {
                ui.label("RT не активен · используется обычный режим");
            }
            ui.add(
                egui::Slider::new(&mut l.scale, 0.25..=1.)
                    .step_by(0.05)
                    .text("Масштаб"),
            );
            ui.horizontal(|ui| {
                ui.label("Тени");
                for (v, name) in [
                    (ShadowMode::Off, "Нет"),
                    (ShadowMode::Hard, "Чёткие"),
                    (ShadowMode::Smooth, "Мягкие"),
                ] {
                    ui.selectable_value(&mut l.shadows, v, name);
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut l.gi, "GI");
                ui.checkbox(&mut l.reflections, "Отражения");
                ui.checkbox(&mut l.taa, "TAA");
                ui.checkbox(&mut l.shafts, "Лучи света");
            });
            ui.separator();
            ui.add(egui::Slider::new(&mut l.angle, -90.0..=180.).text("Угол солнца"));
            ui.add(egui::Slider::new(&mut l.sun, 0.0..=4.).text("Свет"));
            ui.add(egui::Slider::new(&mut l.exposure, 0.05..=3.).text("Экспозиция"));
            ui.add(egui::Slider::new(&mut l.saturation, 0.5..=1.5).text("Насыщенность"));
            ui.add(egui::Slider::new(&mut l.bloom, 0.0..=1.).text("Свечение"));
            ui.add(egui::Slider::new(&mut l.space_haze, 0.0..=2.).text("Космическая дымка"));
            ui.add(egui::Slider::new(&mut l.lunar_tint, 0.0..=1.).text("Лиловый оттенок"));
            ui.horizontal(|ui| {
                ui.color_edit_button_rgb(&mut l.fog);
                ui.add(egui::Slider::new(&mut l.density, 0.0..=0.25).text("Туман"));
            });
            ui.horizontal(|ui| {
                for (save, name) in [(true, "Сохранить"), (false, "Загрузить")] {
                    if ui.button(name).clicked() {
                        selection.1 = match preset(&mut l, save) {
                            Ok(()) => format!("{name} · готово"),
                            Err(e) => e.to_string(),
                        };
                    }
                }
                if ui.button("Сброс").clicked() {
                    *l = default();
                }
            });
            ui.separator();
            ui.strong("Поставить под прицел");
            ui.horizontal_wrapped(|ui| {
                for (i, (name, _, _)) in MODELS.iter().enumerate() {
                    if ui.button(*name).clicked() {
                        match place(&world.0, &pilot.0, i, &mut *cache) {
                            Ok(prop) => {
                                selection.0 = Some(commands.spawn(prop).id());
                                selection.1.clear();
                            }
                            Err(e) => selection.1 = e.to_string(),
                        }
                    }
                }
            });
            ui.label(&selection.1);
            for (e, mut prop) in &mut props {
                if ui
                    .selectable_label(
                        selection.0 == Some(e),
                        format!("{} · {}", prop.name, e.index()),
                    )
                    .clicked()
                {
                    selection.0 = Some(e);
                }
                if selection.0 == Some(e) {
                    let model = &mut prop.model;
                    if !model.asset.animations.is_empty() {
                        let previous_clip = model.animation;
                        let label = previous_clip.map_or("Статично", |i| model.asset.animations[i].name.as_str());
                        egui::ComboBox::from_id_salt(("clip", e))
                            .selected_text(label)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut model.animation, None, "Статично");
                                for (i, clip) in model.asset.animations.iter().enumerate() {
                                    ui.selectable_value(&mut model.animation, Some(i), &clip.name);
                                }
                            });
                        if model.animation != previous_clip {
                            prop.animation_started_at = time.elapsed_secs_f64();
                        }
                    }
                    ui.add(egui::Slider::new(&mut prop.yaw, -180.0..=180.).text("Поворот"));
                    ui.add(
                        egui::Slider::new(&mut prop.lift, -5.0..=60.0).text("Высота в вокселях"),
                    );
                    ui.add(egui::Slider::new(&mut prop.scale, 0.1..=4.0).text("Размер"));
                    if ui.button("Перенести под прицел").clicked() {
                        let p = &pilot.0;
                        if let Some(hit) =
                            vi_world::raycast(&world.0, p.eye(&world.0), p.view_dir(&world.0), 800.)
                        {
                            prop.anchor = hit.point;
                            prop.up = (hit.point - world.0.center()).normalize();
                            selection.1.clear();
                        } else {
                            selection.1 = "Наведите центр экрана на грунт".into();
                        }
                    }
                    if ui.button("Удалить").clicked() {
                        commands.entity(e).despawn();
                        selection.0 = None;
                    }
                }
            }
        });
    Ok(())
}
#[derive(Resource, Default)]
struct Timing {
    samples: Vec<f32>,
    label: String,
    limit: Option<usize>,
    warm: u32,
}
fn measure(
    mut t: ResMut<Timing>,
    report: Res<VoxelRenderReport>,
    time: Res<Time<Real>>,
    mut exit: MessageWriter<AppExit>,
) {
    if !report.ready || report.preparing || report.frames_drawn == 0 {
        t.label = "Подготовка рендера…".into();
        return;
    }
    t.warm += 1;
    if t.warm <= 60 {
        return;
    }
    t.samples.push(time.delta_secs() * 1000.);
    if t.samples.len() >= t.limit.unwrap_or(120) {
        t.samples.sort_unstable_by(f32::total_cmp);
        let s = &t.samples;
        let n = s.len();
        let avg = s.iter().sum::<f32>() / n as f32;
        let over = s.iter().filter(|&&ms| ms > 1000.0 / 60.0).count();
        t.label = format!(
            "{:.0} FPS · {:.2} мс · p95 {:.2} · p99 {:.2}",
            1000. / avg,
            avg,
            s[(95 * n).div_ceil(100) - 1],
            s[(99 * n).div_ceil(100) - 1]
        );
        if t.limit.is_some() {
            println!(
                "PREVIEW {:?} {n} {} over_budget={over}",
                report.size, t.label
            );
            exit.write(AppExit::Success);
        }
        t.samples.clear();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preset_roundtrip_and_invalid_numbers() {
        let look = Look {
            space_haze: 0.47,
            lunar_tint: 0.88,
            ..default()
        };
        let mut restored: Look = ron::from_str(&ron::to_string(&look).unwrap()).unwrap();
        assert!(restored == look && restored.valid());
        restored.fog[0] = f32::NAN;
        assert!(!restored.valid());
    }
    #[test]
    fn preview_props_land_on_ground() {
        let world = vi_world::test_util::moon_world(160);
        let p = camera(&world, 28., -0.85);
        let mut cache = default::<[Option<Arc<ModelAsset>>; MODELS.len()]>();
        for i in 0..MODELS.len() {
            let prop = place(&world, &p, i, &mut cache).unwrap();
            assert!(prop.height.is_finite() && prop.height > 0.);
            let transform = Mat4::from_scale_rotation_translation(
                Vec3::splat(prop.height),
                Quat::from_rotation_arc(Vec3::Y, prop.up),
                prop.anchor,
            ) * Mat4::from_translation(-prop.offset);
            let bottom = prop.model.asset.posed_points(None, 0.0, false, None).into_iter()
                .map(|p| (transform.transform_point3(p) - prop.anchor).dot(prop.up))
                .reduce(f32::min).unwrap();
            assert!(bottom.abs() < 1e-3, "{}: {bottom}", prop.name);
        }
    }
}
