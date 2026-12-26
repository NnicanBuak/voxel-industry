use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
#[cfg(any(debug_assertions, test))]
use anyhow::Context;
use glam::{Vec2, Vec3};
use vi_core::config::WorldConfig;
use vi_core::units::VOXELS_PER_METRE as VPM;
use vi_core::{FootPressure, MaterialRegistry};
use vi_machines::{basis_rotation, MachineBudget, MachineSystem};
use vi_physics::{Jetpack, Player, PlayerConfig, PlayerInput};
use vi_render::{Camera, GraphicsBackend, ObjectInstance, PreviewBox, PreviewKind, SceneParams};
use vi_sim::{GranularSim, SimBudget};
use vi_world::{raycast, raycast_where, RayHit, VoxelWorld};

use crate::build_pose::{BuildVerdict, BUILD_REACH_M};
use crate::meteors::MeteorSystem;
use crate::moon_step::{ship_fraction, step_body};
use crate::player_model::{ModelPose, PlayerModel};
use crate::profiling::SimTimings;
use crate::scene::{top_solid_radius, SkyLayout, Spawn};
use crate::sim_worker::{configure_simulation_area, SimWorker, TickRequest};
use crate::tool_model::{self, Basis, HeldTool, ToolPalette};
use crate::tools::{Tool, ToolInput, Toolbelt};

/// Seed of the meteor sky; the same seed replays the same falls.
const METEOR_SEED: u64 = 0x4D45_5445_4F52;

/// Largest integer balance for which every credit remains exactly representable.
pub(crate) const DEBUG_MAX_CREDITS: f64 = 9_007_199_254_740_991.0;

/// Granular simulation and machine rate, ticks per second.
pub const SIM_HZ: f32 = 30.0;
/// Player physics rate, steps per second.
pub const PHYSICS_HZ: f32 = 60.0;
/// Tool reach, metres.
pub const REACH_M: f32 = 20.0;
/// Distance from the rocket to the player's starting position on the pad, metres.
const PLAYER_BEHIND_M: f32 = 3.6;
/// View pitch at the launch site, radians (positive looks up).
const SPAWN_PITCH_RAD: f32 = 0.28;
const MAX_SIM_TICKS_PER_FRAME: u32 = 3;
const SIM_TIMING_LOG_CAP: usize = 64;
const MAX_PHYSICS_STEPS_PER_FRAME: u32 = 6;
/// Rock fragments within this distance of the feet collide with the player, metres.
const FRAGMENT_COLLIDER_REACH_M: f32 = 12.0;
/// Most rock fragments drawn at once (nearest to the eye); each costs a ray-marched box.
pub const MAX_DRAWN_FRAGMENTS: usize = 64;
/// Smaller fragments are pebbles the player walks over.
const FRAGMENT_COLLIDER_MIN_VOXELS: u32 = 64;
/// Below this fraction of surface gravity the player is in open space and dies.
const SPACE_DEATH_GRAVITY_FRACTION: f32 = 0.10;
/// Third-person camera: behind the eyes and to the right of the head, metres. The crosshair
/// stays on the aim ray, which is shifted sideways with the camera and keeps its direction.
const THIRD_PERSON_BACK_M: f32 = 3.0;
const THIRD_PERSON_SIDE_M: f32 = 0.5;
/// Gap kept between the third-person camera and terrain, metres.
const THIRD_PERSON_CLEARANCE_M: f32 = 0.2;
/// Closer than this the camera is inside the head and the body is left undrawn, metres.
const THIRD_PERSON_MIN_BACK_M: f32 = 0.8;
/// Third-person aim converges on the screen-centre ray at its first hit, or this far (metres)
/// when nothing is hit; closer than `AIM_MIN_POINT_M` the head's own view direction is used.
const AIM_FAR_M: f32 = 120.0;
const AIM_MIN_POINT_M: f32 = 0.3;

#[cfg(test)]
#[path = "locomotion_tests.rs"]
mod locomotion_tests;

#[cfg(test)]
#[path = "removal_tests.rs"]
mod removal_tests;

/// Snapshot of the moon's physical state for the HUD and logs.
#[derive(Clone, Copy, Debug)]
pub struct MoonReport {
    /// Mass left, 1 = intact.
    pub mass_fraction: f64,
    /// Mass shipped off the moon so far, tonnes.
    pub shipped_tonnes: f64,
    /// Gravity at the player, m/sВІ, and as a fraction of the intact moon's surface gravity.
    pub gravity: f32,
    pub gravity_fraction: f32,
    /// Angle between local up and the direction away from the moon's centre, degrees.
    pub tilt_deg: f32,
    /// Rotation period, days.
    pub spin_period_days: f64,
    /// Spin rate relative to the orbital rate; 1 = tidally locked (Earth stands still).
    pub spin_ratio: f64,
    /// Grains of debris in flight.
    pub grains: usize,
}

/// Ages of the currently held movement controls, in seconds; released controls are unused.
#[derive(Clone, Copy, Debug)]
pub struct MovementTiming {
    pub forward: f32,
    pub right: f32,
    pub up: f32,
    pub jump: f32,
    pub sprint: f32,
    pub crouch: f32,
}

impl Default for MovementTiming {
    fn default() -> Self {
        Self { forward: f32::INFINITY, right: f32::INFINITY, up: f32::INFINITY,
            jump: f32::INFINITY, sprint: f32::INFINITY, crouch: f32::INFINITY }
    }
}

impl MovementTiming {
    fn changes(self) -> [f32; 6] {
        [self.forward, self.right, self.up, self.jump, self.sprint, self.crouch]
    }

    fn at(self, mut input: PlayerInput, seconds_ago: f32) -> PlayerInput {
        if self.forward < seconds_ago { input.forward = 0.0; }
        if self.right < seconds_ago { input.right = 0.0; }
        if self.up < seconds_ago { input.up = 0.0; }
        if self.jump < seconds_ago { input.jump = false; }
        if self.sprint < seconds_ago { input.sprint = false; }
        if self.crouch < seconds_ago { input.crouch = false; }
        input
    }
}

/// Input gathered over one rendered frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameInput {
    pub movement: PlayerInput,
    /// `None` is scripted input held all frame. Real keys each retain their own press time.
    pub movement_timing: Option<MovementTiming>,
    pub primary: bool,
    pub secondary: bool,
}

#[cfg(test)]
mod input_tests {
    use super::*;
    use vi_world::test_util::{load_config, load_materials};

    #[test]
    fn meteor_wake_reaches_the_depth_tested_object_pass_and_not_gltf() {
        let mut game = Game::new(load_config(256), load_materials()).unwrap();
        let base_models = game.model_instances().len();
        let up = Vec3::Y;
        let pos = game.world.center() + up * (game.world.radius() + 40.0);
        game.meteors.spawn_towards(1, pos, -up, &game.world);
        assert_eq!(game.meteors.active.len(), 1);
        let all: Vec<_> = game.object_instances().into_iter()
            .filter(|o| o.material & ObjectInstance::METEOR != 0).collect();
        let overlay: Vec<_> = game.overlay_instances().into_iter()
            .filter(|o| o.material & ObjectInstance::METEOR != 0).collect();
        assert_eq!(all.len(), overlay.len(), "no meteor part can disappear into a generic model");
        assert!(overlay.len() > 5);
        assert!(overlay.iter().all(|o| o.block >= 0.0), "plasma must be depth tested against terrain");
        assert!(overlay.iter().any(|o| o.material & (3 << ObjectInstance::METEOR_PLASMA_SHIFT) == 0));
        for heat in 1..=3 {
            assert!(overlay.iter().any(|o| ((o.material >> ObjectInstance::METEOR_PLASMA_SHIFT) & 3) == heat));
        }
        assert_eq!(game.model_instances().len(), base_models, "no duplicate ordinary glTF meteor");
    }

    #[test]
    fn rail_cargo_packages_show_loaded_material_only() {
        use vi_machines::rail::{RailBuild, RailCartPhase, RailLane};
        let mut game = Game::new(load_config(256), load_materials()).unwrap();
        let (source, _, section) = crate::scenarios::build_monorail(&mut game).unwrap();
        let material = game.world.materials().require("regolith").unwrap();
        let length = game.machines.rails().sections()[0].path.len_m();
        crate::scenarios::place_monorail(&mut game, RailBuild::Cart {
            section, distance_m: length * 0.5, lane: RailLane::Lower,
        }).unwrap();
        let scale = vi_core::units::RAIL_SCALE * vi_core::units::VOXELS_PER_METRE;
        let half = (Vec3::new(0.021, 0.022, 0.020) * scale).to_array();
        let packages = |game: &Game| game.object_instances_with_held(false).into_iter()
            .filter(|object| object.half_extents == half).collect::<Vec<_>>();
        assert!(packages(&game).is_empty());
        assert_eq!(game.machines.inventory_add(source, material, 64, game.world.materials()), 64);
        for _ in 0..300 {
            game.machines.tick(&mut game.world);
            let cart = &game.machines.rails().carts()[0];
            if cart.lane == RailLane::Upper && matches!(cart.phase, RailCartPhase::Travelling)
                && !cart.cargo.is_empty() { break; }
        }
        assert_eq!(game.machines.rails().carts()[0].cargo.get(&material), Some(&64));
        let rendered = packages(&game);
        assert_eq!(rendered.len(), 8);
        assert!(rendered.iter().all(|package| package.material == u32::from(material)));
    }

    #[test]
    fn published_flight_visual_phase_ignores_the_async_submission_accumulator() {
        let mut game=Game::new(load_config(96),load_materials()).unwrap();
        game.start_background_simulation().unwrap();
        game.presentation.clock.publish();
        game.presentation.clock.advance(0.012);
        let a=game.tick_alpha();
        assert!(a>0.0 && a<1.0);
        // Submission subtracts a tick independently of when the result reaches
        // the mirror. Changing that accumulator must never rewind a visible flight.
        game.sim_acc=0.030;
        assert_eq!(game.tick_alpha(),a);
        game.sim_acc=0.001;
        assert_eq!(game.tick_alpha(),a);
        game.presentation.clock.advance(0.010);
        let b=game.tick_alpha(); assert!(b>a);
        let from=Vec3::ZERO; let to=Vec3::X*4.0;
        let before=from.lerp(to,a); let after=from.lerp(to,b);
        assert!(after.x>before.x && after.x<=to.x);
        game.presentation.clock.publish();
        assert_eq!(game.tick_alpha(),0.0);
        game.paused=true;assert_eq!(game.tick_alpha(),1.0);
    }

    #[test]
    fn interpolated_cart_model_and_every_cargo_package_share_one_pose() {
        use vi_machines::rail::{RailBuild,RailCartPhase,RailLane};
        let mut game=Game::new(load_config(256),load_materials()).unwrap();
        let (source,_,section)=crate::scenarios::build_monorail(&mut game).unwrap();
        let material=game.world.materials().require("regolith").unwrap();
        let length=game.machines.rails().sections()[0].path.len_m();
        crate::scenarios::place_monorail(&mut game,RailBuild::Cart{section,distance_m:length*0.5,lane:RailLane::Lower}).unwrap();
        assert_eq!(game.machines.inventory_add(source,material,64,game.world.materials()),64);
        for _ in 0..300 {
            game.machines.tick(&mut game.world);
            let c=&game.machines.rails().carts()[0];
            if c.lane==RailLane::Upper && c.phase==RailCartPhase::Travelling && !c.cargo.is_empty() {break;}
        }
        let cart=&game.machines.rails().carts()[0];
        assert_eq!(cart.cargo.get(&material),Some(&64));
        let start=game.machines.rail_cart_pose(cart).unwrap();
        game.presentation.seed(&game.machines,None);
        game.machines.tick(&mut game.world);
        game.presentation.update(&game.machines,None,1.0);
        let cart=&game.machines.rails().carts()[0];
        let end=game.machines.rail_cart_pose(cart).unwrap();
        assert!(start.position.distance(end.position)>0.01);
        let scale=vi_core::units::RAIL_SCALE*vi_core::units::VOXELS_PER_METRE;
        let half=(Vec3::new(0.021,0.022,0.020)*scale).to_array();
        for alpha in [0.0,0.25,0.5,0.75,1.0] {
            game.sim_acc=alpha/SIM_HZ;
            let cart=&game.machines.rails().carts()[0];
            let pose=game.presentation.cart_pose(&game.machines,cart,game.tick_alpha()).unwrap();
            assert!(pose.position.abs_diff_eq(start.position.lerp(end.position,alpha),1e-4));
            let expected=game.rail_models.cart_instance(pose);
            let models=game.model_instances();
            assert!(models.iter().any(|m| std::sync::Arc::ptr_eq(&m.asset,&expected.asset) && m.transform.abs_diff_eq(expected.transform,1e-4)));
            let packages:Vec<_>=game.object_instances_with_held(false).into_iter().filter(|o|o.half_extents==half).collect();
            assert_eq!(packages.len(),8);
            for (slot,package) in packages.iter().enumerate() {
                let x=if slot%2==0{-0.024}else{0.024};
                let z=-0.075+(slot/2) as f32*0.045;
                let expected=pose.position+pose.rotation*(Vec3::new(x,0.122,z-0.097_225)*scale);
                assert!(Vec3::from_array(package.center).abs_diff_eq(expected,1e-4));
            }
        }
    }

    #[test]
    fn light_cube_mesh_and_emitter_follow_the_same_interpolated_position() {
        let mut game=Game::new(load_config(96),load_materials()).unwrap();
        let position=game.world.center()+Vec3::Y*(game.world.generator().surface_radius(Vec3::Y)+10.0);
        game.tools.light_cubes.push(crate::tools::LightCube::new(position,Vec3::X*10.0,3));
        game.tick(ToolInput::default());
        let end=game.tools.light_cubes[0].position;
        assert!(end.distance(position)>1e-3);
        let glow=u32::from(game.world.materials().require("light_cube_green").unwrap());
        for alpha in [0.0,0.5,1.0] {
            game.sim_acc=alpha/SIM_HZ;
            let expected=position.lerp(end,alpha);
            assert!(game.light_cube_emitters()[0].0.abs_diff_eq(expected,1e-4));
            let objects=game.object_instances_with_held(false);
            assert!(objects.iter().any(|o|o.material==glow && Vec3::from_array(o.center).abs_diff_eq(expected,1e-4)),"beacon geometry and emitter differ at alpha={alpha}");
        }
        assert_eq!(game.tools.light_cubes[0].position,end,"rendering cannot change the actual object");
    }

    #[test]
    fn dying_in_open_space_returns_player_to_an_unoccupied_pad() {
        let mut game = Game::new(load_config(640), load_materials()).unwrap();
        game.install_launch_site();
        assert!(game.stand_at_free_pad());
        let blocked = game.player.feet;
        let up = game.player.up(&game.world);
        let rock = game.world.materials().require("regolith").unwrap();
        game.world.set((blocked + up * 8.0).floor().as_ivec3(), rock);
        assert!(!game.player.can_stand_at(&game.world, blocked));
        let away = (game.spawn.feet - game.world.center()).normalize();
        game.player.feet = game.world.center() + away * game.world.boundary_radius() * 0.9;
        assert!(game.moon_report().gravity_fraction < SPACE_DEATH_GRAVITY_FRACTION);
        assert!(!game.player.can_stand_at(&game.world, game.player.feet));
        game.paused = true;
        game.update_space_death();
        assert!(!game.player.can_stand_at(&game.world, game.player.feet), "a paused game does not kill");
        game.paused = false;
        game.update_space_death();
        assert_ne!(game.player.feet, blocked);
        assert!(game.player.can_stand_at(&game.world, game.player.feet));
        assert_eq!(game.player.velocity, Vec3::ZERO);
    }

    #[test]
    fn the_player_survives_while_gravity_holds() {
        let mut game = Game::new(load_config(640), load_materials()).unwrap();
        let spawn = game.player.feet;
        game.update_space_death();
        assert_eq!(game.player.feet, spawn);
    }

    #[test]
    fn third_person_pulls_the_view_back_and_keeps_the_aim_ray_parallel() {
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        let eye = game.camera();
        let body = |game: &Game| game.model_instances().into_iter().find(|m| !m.asset.animations.is_empty() && m.looping && m.layer != vi_render::ModelLayer::World).unwrap();
        // First person: the body only casts its shadow.
        assert!(body(&game).shadow_only);
        assert_eq!(body(&game).layer, vi_render::ModelLayer::Player);
        assert!(game.model_instances().iter().any(|m| m.layer == vi_render::ModelLayer::Viewmodel));
        assert_eq!(game.view_camera().position, eye.position);
        game.cycle_view();
        let aim = game.camera();
        let view = game.view_camera();
        assert_eq!(view.forward, eye.forward);
        // The aim starts at the head and the view sits behind the shoulder line, along the view direction.
        assert!(aim.position.distance(game.player.eye(&game.world)) < 1e-3);
        assert!(view.position.distance(aim.position) <= (THIRD_PERSON_BACK_M * THIRD_PERSON_BACK_M + THIRD_PERSON_SIDE_M * THIRD_PERSON_SIDE_M).sqrt() * VPM + 1e-3);
        assert!(!body(&game).shadow_only || view.position.distance(aim.position) < THIRD_PERSON_MIN_BACK_M * VPM * 1.5);
        if !body(&game).shadow_only {
            assert!(game.model_instances().iter().all(|m| m.layer != vi_render::ModelLayer::Viewmodel));
        }
        // Scripted cameras never use the rig.
        game.camera_override = Some(eye);
        assert_eq!(game.view_camera().position, eye.position);
        assert!(body(&game).shadow_only);
        assert!(game.model_instances().iter().all(|m| m.layer != vi_render::ModelLayer::Viewmodel));
    }

    #[test]
    fn first_person_draws_no_body_or_arms_only_the_tool_while_the_whole_body_casts_the_shadow() {
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        // The body is the first player-layer model; idle is procedural, so it may have no clip.
        let is_body = |m: &vi_render::ModelInstance| m.layer == vi_render::ModelLayer::Player;
        for tool in [Tool::Shovel, Tool::HandDrill, Tool::Vacuum, Tool::Pickaxe, Tool::Dynamite, Tool::DrillVacuum] {
            game.tools.tool = tool;
            // Helmet setting (F1) no longer affects the first-person hands or tool.
            for helmet in [true, false] {
                game.graphics.player_model_visible = helmet;
                let models = game.model_instances();
                let body_asset = models.iter().find(|m| is_body(m)).expect("body").asset.clone();
                let bodies: Vec<_> = models.iter().filter(|m| std::sync::Arc::ptr_eq(&m.asset, &body_asset)).collect();
                assert!(bodies.iter().all(|m| m.shadow_only), "{tool:?}: a body mesh is drawn in the main pass");
                let shadow = bodies.first().expect("full body shadow");
                assert!(shadow.pose_tweak.as_ref().is_none_or(|t| t.hidden_meshes.is_empty()), "the shadow body keeps every mesh");
                // The held item is still drawn in the foreground pass.
                assert!(models.iter().any(|m| !m.shadow_only && m.layer == vi_render::ModelLayer::Viewmodel), "{tool:?}: the tool is not drawn");
                assert!(models.iter().all(|m| m.shadow_only || !std::sync::Arc::ptr_eq(&m.asset, &body_asset)));
            }
        }
        // A scripted camera sees no foreground models.
        game.camera_override = Some(game.camera());
        assert!(game.model_instances().iter().all(|m| m.layer != vi_render::ModelLayer::Viewmodel));
    }

    #[test]
    fn tools_stay_in_the_hands_at_a_reachable_target() {
        use vi_render::ModelLayer;

        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        game.player.grounded = true;
        let (eye, look) = game.aim_eye_look();
        let target = RayHit {
            cell: glam::IVec3::ZERO, normal: glam::IVec3::Y,
            distance: VPM, point: eye + look * VPM, material: 1,
        };
        for tool in [Tool::Shovel, Tool::HandDrill, Tool::Pickaxe, Tool::DrillVacuum] {
            game.tools.tool = tool;
            game.target = None;
            let idle = game.model_instances();
            assert!(idle.iter().any(|m| m.layer == ModelLayer::Viewmodel));
            let world_models = idle.iter().filter(|m| m.layer == ModelLayer::World).count();

            game.target = Some(target);
            let aimed = game.model_instances();
            assert!(aimed.iter().any(|m| m.layer == ModelLayer::Viewmodel));
            assert_eq!(aimed.iter().filter(|m| m.layer == ModelLayer::World).count(), world_models);
            let idle_tool = idle.iter().find(|m| m.layer == ModelLayer::Viewmodel).unwrap();
            let aimed_tool = aimed.iter().find(|m| m.layer == ModelLayer::Viewmodel).unwrap();
            assert!(idle_tool.transform.abs_diff_eq(aimed_tool.transform, 1e-4));

            game.target = Some(RayHit { distance: 4.0 * VPM, point: eye + look * (4.0 * VPM), ..target });
            assert!(game.model_instances().iter().any(|m| m.layer == ModelLayer::Viewmodel));
        }

        game.target = Some(target);
        game.tools.tool = Tool::Shovel;
        let blade = game.shovel_blade_point().unwrap();
        game.target = None;
        assert!(game.shovel_blade_point().unwrap().abs_diff_eq(blade, 1e-4));

        game.player.grounded = false;
        game.player.velocity = -game.player.up(&game.world) * (5.0 * VPM);
        game.update_body_rig(0.25, false);
        for third_person in [false, true] {
            game.third_person = third_person;
            let models = game.model_instances();
            let visible = game.player_body_visible(&game.player);
            assert_eq!(models.iter().any(|m| m.layer == ModelLayer::Viewmodel), !visible);
            assert_eq!(models.iter().filter(|m| m.layer == ModelLayer::Player).count(), 1);
            assert!(models.iter().filter(|m| m.layer == ModelLayer::Player).all(|m| m.asset.animation_index("Lopata_Kopka").is_none()));
        }
    }

    /// Actual imported/box vertices, not only model counts: a foreground tool
    /// must intersect the screen and keep a substantial silhouette.
    fn foreground_vertices(models: &[vi_render::ModelInstance], camera: Camera) -> Vec<Vec3> {
        let forward = camera.forward.normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        models.iter().filter(|m| m.layer == vi_render::ModelLayer::Viewmodel && !m.shadow_only)
            .flat_map(|m| m.asset.posed_points(m.animation, m.time, m.looping, m.pose_tweak.as_deref())
                .into_iter().map(move |p| {
                    let d = m.transform.transform_point3(p) - camera.position;
                    Vec3::new(right.dot(d), up.dot(d), forward.dot(d))
                })).collect()
    }

    fn assert_visible_foreground(points: &[Vec3], tool: Tool, phase: f32) {
        assert!(!points.is_empty(), "{tool:?} has no foreground geometry");
        for aspect in [4.0/3.0, 16.0/9.0, 21.0/9.0] {
            let tan = (vi_render::VIEWMODEL_FOV_Y*0.5).tan();
            let mut lo = glam::Vec2::splat(f32::INFINITY);
            let mut hi = glam::Vec2::splat(f32::NEG_INFINITY);
            let mut visible = 0;
            for p in points {
                assert!(p.is_finite() && p.z > 0.05, "{tool:?} phase={phase}: vertex behind near plane {p:?}");
                let ndc = glam::Vec2::new(p.x/(p.z*tan*aspect), p.y/(p.z*tan));
                if ndc.abs().max_element() < 1.0 { visible += 1; }
                lo = lo.min(ndc); hi = hi.max(ndc);
            }
            // Some intentional edge clipping is fine, but the useful tool
            // silhouette stays present at every tested phase and viewport.
            assert!(visible*3 >= points.len(), "{tool:?} phase={phase} aspect={aspect}: only {visible}/{} vertices visible ({lo:?}..{hi:?})",points.len());
            let extent = hi.min(glam::Vec2::ONE)-lo.max(-glam::Vec2::ONE);
            assert!(extent.min_element() > 0.045, "{tool:?} phase={phase} tiny silhouette {extent:?}");
        }
    }

    #[test]
    fn camera_tools_are_invariant_to_look_pitch_flight_and_body_rig() {
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        game.skip_tutorial();
        let tools = [Tool::Shovel, Tool::HandDrill, Tool::DrillVacuum, Tool::Vacuum, Tool::Pickaxe,
            Tool::Dynamite, Tool::LightCube, Tool::Build(vi_machines::MachineKind::Platform), Tool::Rail(crate::tools::RailTool::Track)];
        for tool in tools {
            game.tools.tool = tool;
            game.player.walk_amount = 0.0;
            game.player.pitch = 0.0;
            game.player.grounded = true;
            game.player.velocity = Vec3::ZERO;
            game.update_body_rig(0.25, false);
            let rest = foreground_vertices(&game.model_instances(), game.view_camera());
            assert_visible_foreground(&rest, tool, 0.0);
            for grounded in [true, false] {
                game.player.grounded = grounded;
                game.player.velocity = if grounded { Vec3::ZERO } else { -game.player.up(&game.world)*(5.0*VPM) };
                for pitch in [-1.55, -0.75, 0.0, 0.75, 1.55] {
                    game.player.pitch = pitch;
                    game.update_body_rig(0.25, false);
                    assert!(game.view_camera().forward.abs_diff_eq(game.player.view_dir(&game.world), 1e-5));
                    let models = game.model_instances();
                    let points = foreground_vertices(&models, game.view_camera());
                    assert_eq!(points.len(), rest.len(), "{tool:?} depends on body rig");
                    assert!(points.iter().zip(&rest).all(|(a,b)| a.abs_diff_eq(*b, 0.002)),
                        "{tool:?} moved relative to camera at pitch {pitch}, grounded={grounded}");
                    assert_visible_foreground(&points, tool, 0.0);
                    assert!(models.iter().filter(|m| m.layer == vi_render::ModelLayer::Player).all(|m| m.shadow_only));
                }
            }
        }
    }

    #[test]
    fn camera_tools_keep_action_strokes_nozzles_and_blade_payload_visible() {
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        game.skip_tutorial();
        let avatar = &game.scene.avatar().model;
        let camera = game.view_camera();
        let sand = u32::from(game.world.materials().require("regolith").unwrap());
        for tool in [Tool::Shovel, Tool::HandDrill, Tool::DrillVacuum, Tool::Vacuum, Tool::Pickaxe,
            Tool::Dynamite, Tool::LightCube, Tool::Build(vi_machines::MachineKind::Platform), Tool::Rail(crate::tools::RailTool::Track)] {
            let mut previous = None;
            let mut changed = false;
            for i in 0..=10 {
                let phase=i as f32/10.0;
                let held = HeldTool { tool, fill: 1.0, working: i > 0, time: phase*0.5, swing: Some(phase),
                    visual_swing: None, level: 4, payload: (tool == Tool::Shovel).then_some((sand, 0.7)) };
                let camera_pose = crate::player_model::ViewmodelPose::new(camera, held, phase, phase*6.28, 1.0, Some(phase), phase);
                let mut models = Vec::new();
                game.append_camera_tool_models(&mut models, camera_pose);
                assert!(models.iter().all(|m| m.layer == vi_render::ModelLayer::Viewmodel && !m.shadow_only));
                let points = foreground_vertices(&models, camera);
                assert_visible_foreground(&points, tool, phase);
                if let Some(p) = previous { changed |= points[0].distance(p) > 0.01; }
                previous = Some(points[0]);
                if matches!(tool, Tool::HandDrill | Tool::DrillVacuum) {
                    let drill = avatar.viewmodel_instance(camera_pose).unwrap();
                    assert_eq!(drill.animation.is_some(), held.working);
                    if tool == Tool::DrillVacuum { assert_eq!(models.len(), 5, "four collar parts plus animated drill"); }
                }
                if tool == Tool::Shovel { assert_eq!(models.len(), 2, "loaded shovel plus attached heap"); }
                if matches!(tool, Tool::DrillVacuum | Tool::Vacuum) {
                    let (nozzle, axis) = avatar.viewmodel_mouth(camera_pose).unwrap();
                    assert!(nozzle.is_finite() && axis.dot(camera.forward) > 0.9);
                }
            }
            assert!(changed,"{tool:?}: camera action/idle animation was frozen");
        }
    }

    #[test]
    fn resting_shovel_has_the_blade_ahead_of_the_handle_and_open_upward() {
        let game = Game::new(load_config(96), load_materials()).unwrap();
        let camera = game.view_camera();
        let avatar = &game.scene.avatar().model;
        let held = HeldTool { tool: Tool::Shovel, fill: 0.0, working: false, time: 0.0,
            swing: None, visual_swing: None, level: 1, payload: None };
        let pose = crate::player_model::ViewmodelPose::new(camera, held, 0.0, 0.0, 0.0, None, 0.0);
        let model = avatar.viewmodel_instance(pose).unwrap();
        let blade = avatar.shovel_blade_point(&model);
        let handle = model.transform.transform_point3(Vec3::new(0.0, 0.12, 0.0));
        assert!((blade - handle).dot(camera.forward) > VPM * 0.30);
        let heap = avatar.shovel_heap(&model, 1, 0.7).unwrap();
        let dish_up = glam::Quat::from_array(heap.rotation) * Vec3::Z;
        assert!(dish_up.dot(camera.up) > 0.4, "dish normal: {dish_up:?}");
    }

    #[test]
    fn active_mining_view_pose_contacts_real_surface_but_idle_and_vacuum_remain_foreground() {
        use vi_render::ModelLayer;
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        game.skip_tutorial();
        let (eye, look) = game.aim_eye_look();
        let point = eye + look * (VPM * 0.9);
        let cell = point.floor().as_ivec3();
        let solid = game.world.materials().require("breccia").unwrap();
        let sand = game.world.materials().require("regolith").unwrap();
        for (tool, material, contact) in [(Tool::Shovel, sand, true), (Tool::Pickaxe, solid, true),
            (Tool::HandDrill, solid, true), (Tool::DrillVacuum, solid, true),
            (Tool::DrillVacuum, sand, false), (Tool::Vacuum, sand, false)] {
            game.tools.tool = tool;
            game.world.set(cell, material);
            // Unlocking the combined tool is not needed to exercise a committed visual swing.
            let held = HeldTool { tool, fill: 0.0, working: true, time: 0.0, swing: Some(0.0),
                visual_swing: None, level: 1, payload: None };
            game.target = Some(RayHit { cell, point, normal: glam::IVec3::Y, distance: VPM*0.9, material });
            game.viewmodel_work = 1.0;
            let posed = game.viewmodel_pose(held);
            assert_eq!(posed.layer == ModelLayer::Player, contact, "{tool:?}");
            if contact {
                let (p,n) = game.tools.viewmodel_work_surface(&game.world, game.target.as_ref(), eye, look).unwrap();
                let end = game.scene.avatar().model.viewmodel_work_point(posed);
                assert!(end.distance(p+n.normalize()*0.025*VPM) < 0.01 * VPM, "{tool:?}: {end:?} vs {p:?}");
                let mut models = Vec::new();
                game.append_camera_tool_models(&mut models, posed);
                assert!(models.iter().all(|m| m.layer == ModelLayer::Player && !m.shadow_only));
            }
            game.viewmodel_work = 0.0;
            assert_eq!(game.viewmodel_pose(HeldTool { swing: None, working: false, ..held }).layer, ModelLayer::Viewmodel);
            game.target = None;
            assert_eq!(game.viewmodel_pose(held).layer, ModelLayer::Viewmodel);
        }
    }

    #[test]
    fn third_person_aim_hits_the_point_under_the_screen_centre() {
        let mut game = Game::new(load_config(640), load_materials()).unwrap();
        crate::scenarios::run(&mut game, "tutorial-resource-natural", 0, 1).unwrap();
        game.camera_override = None;
        for orbit in [false, true] {
            game.third_person = true;
            game.orbit_camera = orbit;
            for (yaw_deg, pitch_deg) in [(0.0f32, -35.0f32), (40.0, -25.0), (-70.0, -45.0), (150.0, -30.0)] {
                game.player.heading = (glam::Quat::from_axis_angle(game.player.up(&game.world), yaw_deg.to_radians()) * game.player.heading).normalize();
                game.player.pitch = pitch_deg.to_radians();
                let (view, aim) = (game.view_camera(), game.camera());
                let reach = 60.0 * VPM;
                let seen = raycast(&game.world, view.position, view.forward, reach).expect("the view ray meets the ground");
                let used = raycast(&game.world, aim.position, aim.forward, reach).expect("the aim ray meets the ground");
                let gap = (seen.point - used.point).length() / VPM;
                // Terrain is stepped voxels (0.1 m): the two rays may meet neighbouring steps.
                assert!(gap < 0.5, "orbit {orbit} yaw {yaw_deg} pitch {pitch_deg}: the tool hits {gap} m from the crosshair point");
                assert!(aim.position.distance(game.player.eye(&game.world)) < 1e-3, "the aim starts at the head");
            }
        }
        // Looking at the sky nothing is hit: the aim still follows the view direction closely.
        game.player.pitch = 60f32.to_radians();
        let (view, aim) = (game.view_camera(), game.camera());
        assert!(aim.forward.dot(view.forward) > 0.999);
    }

    #[test]
    fn third_person_and_orbit_draw_the_body_in_the_main_pass() {
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        for _ in 0..2 {
            game.cycle_view();
            let back = game.camera().position.distance(game.view_camera().position);
            if back < THIRD_PERSON_MIN_BACK_M * VPM {
                continue;
            }
            let models = game.model_instances();
            assert!(models.iter().any(|m| m.layer == vi_render::ModelLayer::Player && !m.shadow_only), "body missing in {}", game.view_name());
            assert!(models.iter().all(|m| m.layer != vi_render::ModelLayer::Viewmodel));
        }
    }

    #[test]
    fn f5_cycles_first_third_and_orbit_views() {
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        let state = |g: &Game| (g.third_person, g.orbit_camera);
        let mut seen = vec![state(&game)];
        for _ in 0..3 {
            game.cycle_view();
            seen.push(state(&game));
        }
        assert_eq!(seen, [(false, false), (true, false), (true, true), (false, false)]);
        game.cycle_view();
        game.cycle_view();
        // Orbit: the camera is centred on the player, no sideways offset.
        let eye = game.player.eye(&game.world);
        let (aim, _) = game.third_person_rig(&game.player).unwrap();
        assert!(aim.distance(eye) < 1e-4, "orbit aim origin {aim:?} vs eye {eye:?}");
        assert_eq!(game.view_name(), "Р’РёРґ РѕС‚ С‚СЂРµС‚СЊРµРіРѕ Р»РёС†Р°: РѕСЂР±РёС‚Р°");
    }

    #[test]
    fn cargo_effect_groups_streams_by_receiver_and_ignores_unrelated_flights() {
        let mut game = Game::new(load_config(640), load_materials()).unwrap();
        game.install_launch_site();
        let (origin, rotation) = game.machines.rocket_placement().unwrap();
        let material = game.world.materials().require("regolith").unwrap();
        let hull = (origin + rotation * Vec3::Y * 15.0).floor().as_ivec3();
        let from = origin + rotation * Vec3::new(0.0, 6.0, 20.0);
        let receiver = game.machines.rocket_receiver_at(hull, from).unwrap();
        for dx in [-2.0, 0.0, 2.0] {
            game.world.fly_rocket_intake(from + rotation * Vec3::X * dx, receiver - Vec3::splat(0.5), material, 10);
        }
        game.world.fly_to(from.floor().as_ivec3(), origin, material, 10);
        assert_eq!(game.suction_funnels().len(), 1);
        let funnels = game.suction_funnels();
        let funnel = &funnels[0];
        assert!((funnel.mouth - receiver).length() < 1e-5);
        let local = rotation.conjugate() * (receiver - origin);
        let expected = if local.x.abs() > local.z.abs() { Vec3::X * local.x.signum() } else { Vec3::Z * local.z.signum() };
        assert!(funnel.axis.dot(rotation * expected) > 0.99);
    }

    #[test]
    fn selecting_construction_latches_heading_and_camera_motion_never_turns_it() {
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        game.machines.grant_everything();
        let cfg = game.machines.progression().clone();
        game.tools.sync_campaign(game.machines.campaign().clone(), cfg.tool_strength, cfg.backpack_capacity_voxels,
            cfg.shovel_capacity_voxels, cfg.dynamite_energy);
        let point = game.world.center() + Vec3::Y * (game.world.radius() + 10.0);
        game.player.feet = point + Vec3::Y * 20.0;
        game.player.heading = Vec3::X;
        game.player.pitch = -std::f32::consts::FRAC_PI_2;
        game.target = Some(RayHit { cell: point.floor().as_ivec3(), normal: glam::IVec3::Y,
            point, distance: 20.0, material: game.materials.require("regolith").unwrap() });
        let tool = Tool::Build(vi_machines::MachineKind::Platform);
        game.select_tool(tool);
        let anchor = game.tools.pose.heading.unwrap();
        let initial = game.build_plan().unwrap().line.rotation;
        assert!((initial * Vec3::Z).dot(Vec3::X) > 0.999);
        for heading in [Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z, Vec3::X] {
            game.player.heading = heading;
            game.player.pitch = 0.4;
            game.select_tool(tool); // Reselecting the same item does not recapture.
            assert_eq!(game.tools.pose.heading, Some(anchor));
            assert!(game.build_plan().unwrap().line.rotation.dot(initial).abs() > 0.99999);
        }
        game.tools.rotate(vi_machines::RotateAxis::Yaw, 1.0, false, false);
        let rotated = game.build_plan().unwrap().line.rotation;
        let expected = initial * glam::Quat::from_rotation_y(45.0_f32.to_radians());
        assert!(rotated.dot(expected).abs() > 0.99999);
        game.player.heading = Vec3::NEG_X;
        assert!(game.build_plan().unwrap().line.rotation.dot(rotated).abs() > 0.99999);
        game.select_tool(Tool::Empty);
        assert!(game.tools.pose.heading.is_none());
        game.select_tool(tool);
        assert!(game.tools.pose.heading.unwrap().dot(anchor).abs() < 0.1);
    }

    #[test]
    fn voxel_highlight_accepts_any_material_and_can_be_cleared() {
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        let material = game.materials.require("anorthosite").unwrap();
        assert_eq!(game.scene_params(false).voxel_highlight, None);
        game.highlight_voxels(Some(material));
        assert_eq!(game.scene_params(false).voxel_highlight, Some(material));
        game.highlight_voxels(None);
        assert_eq!(game.scene_params(false).voxel_highlight, None);
    }

    #[test]
    fn tutorial_surface_fixture_contains_both_resource_and_exposed_rock() {
        let mut game = Game::new(load_config(640), load_materials()).unwrap();
        crate::scenarios::run(&mut game, "tutorial-resource-natural", 0, 1).unwrap();
        let camera = game.camera();
        let right = camera.forward.cross(camera.up).normalize();
        let up = right.cross(camera.forward).normalize();
        let mut counts = std::collections::BTreeMap::new();
        for y in 0..36 { for x in 0..64 {
            let sx = (2.0 * (x as f32 + 0.5) / 64.0 - 1.0) * (camera.fov_y * 0.5).tan() * (16.0 / 9.0);
            let sy = (1.0 - 2.0 * (y as f32 + 0.5) / 36.0) * (camera.fov_y * 0.5).tan();
            let ray = (camera.forward + right * sx + up * sy).normalize();
            if let Some(hit) = raycast(&game.world, camera.position, ray, 1000.0) {
                *counts.entry(game.materials.get(hit.material).display_name.clone()).or_insert(0) += 1;
            }
        } }
        assert!(counts.get("Regolith sand").copied().unwrap_or(0) > 0, "{counts:?}");
        assert!(counts.get("Breccia").copied().unwrap_or(0) > 0, "{counts:?}");
    }

    #[test]
    fn sales_tutorial_advances_on_player_actions() {
        use crate::tutorial::Step;
        use vi_machines::{RocketPhase, SiteModelPose};
        let mut game = Game::new(load_config(640), load_materials()).unwrap();
        game.install_starting_capsule();
        let ship = game.machines.rocket().unwrap();
        assert_eq!(ship.phase, RocketPhase::Arrival);
        assert!(game.machines.model_placements(0.0).all(|m| !matches!(m.site, Some(SiteModelPose::Rocket { .. }))));
        let (origin, rotation) = game.machines.cargo_capsule_placement().unwrap();
        let hull = (origin + rotation * Vec3::Y * (1.5 * VPM)).floor().as_ivec3();
        let material = ship.requirements[0].material;
        assert!(game.machines.is_rocket_cell(hull));
        assert_eq!(game.machines.load_rocket_at(game.world.materials(), hull, material, 1), 0);
        let models = game.model_instances();
        assert!(models.iter().all(|m| m.asset.animation_index("Транспортник_Idle").is_none()));
        let capsule = models.iter().find(|m| m.asset.animation_index("landing_open").is_some()).unwrap();
        let body = models.iter().find(|m| m.layer == vi_render::ModelLayer::Player).unwrap();
        let feet_on_floor = capsule.transform.transform_point3(Vec3::Y * crate::tutorial::CAPSULE_FLOOR_M);
        assert!(feet_on_floor.abs_diff_eq(body.transform.transform_point3(Vec3::ZERO), 1e-3));
        assert!(feet_on_floor.distance(game.player.feet) > 30.0 * VPM);
        let closed = capsule.asset.pose(capsule.animation, capsule.time, capsule.looping);
        game.update_tutorial(9.0);
        assert_eq!(game.machines.rocket().unwrap().phase, RocketPhase::Loading);
        let models = game.model_instances();
        let opened = models.iter().find(|m| std::sync::Arc::ptr_eq(&m.asset, &capsule.asset)).unwrap();
        let open = opened.asset.pose(opened.animation, opened.time, opened.looping);
        assert_ne!(closed, open);
        assert_eq!(open, opened.asset.pose(opened.animation, 2.0, false));
        game.update_tutorial(1.0);
        assert_eq!(game.tutorial.step, Step::FindResource);
        let models = game.model_instances();
        assert!(models.iter().all(|m| m.asset.animation_index("Транспортник_Idle").is_none()));
        let landed = models.iter().find(|m| std::sync::Arc::ptr_eq(&m.asset, &capsule.asset)).unwrap();
        assert!(landed.transform.transform_point3(Vec3::ZERO).abs_diff_eq(origin, 1e-3));
        let reading_time = |step| crate::tutorial::reading_time(crate::tutorial::instruction(step, true));
        game.target = Some(RayHit { cell: glam::IVec3::ZERO, normal: glam::IVec3::Y, distance: 1.0, point: Vec3::ZERO, material });
        game.update_tutorial(0.1);
        assert_eq!(game.tutorial.step, Step::FindResource);
        game.target = None; // The action was observed; looking away must not lose it.
        game.update_tutorial(reading_time(Step::FindResource) - 0.2);
        assert_eq!(game.tutorial.step, Step::FindResource);
        game.update_tutorial(0.2);
        assert_eq!(game.tutorial.step, Step::Inspector);
        game.update_tutorial(reading_time(Step::Inspector) + 0.01);
        assert_eq!(game.tutorial.step, Step::Shovel);
        game.tools.select(Tool::Shovel);
        game.update_tutorial(reading_time(Step::Shovel) + 0.01);
        assert_eq!(game.tutorial.step, Step::Gather);
        game.tools.shovel_load.insert(material, 1);
        game.update_tutorial(reading_time(Step::Gather) + 0.01);
        assert_eq!(game.tutorial.step, Step::Deliver);
        assert_eq!(game.machines.load_rocket_at(game.world.materials(), hull, material, 1), 1);
        game.machines.tick(&mut game.world);
        game.update_tutorial(reading_time(Step::Deliver) + 0.01);
        assert_eq!(game.tutorial.step, Step::Rocket);
        game.refresh_target();
        assert!(game.toggle_rocket_menu());
        game.update_tutorial(0.1);
        assert_eq!(game.tutorial.step, Step::Rocket);
        game.rocket_menu_open = false;
        game.update_tutorial(reading_time(Step::Rocket) + 0.01);
        assert_eq!(game.tutorial.step, Step::Upgrade);
        game.update_tutorial(reading_time(Step::Upgrade) - 0.1);
        assert_eq!(game.tutorial.step, Step::Upgrade);
        game.update_tutorial(0.2);
        assert_eq!(game.tutorial.step, Step::Complete);
        game.machines.tick(&mut game.world);
        assert_eq!(game.machines.rocket().unwrap().phase, RocketPhase::Loading);
    }

    #[test]
    fn multiplayer_landing_slots_are_distinct_deterministic_and_idempotent() {
        let config = load_config(640);
        let materials = load_materials();
        let (created, image) = crate::save::create_lobby_world(config, materials.clone(), false).unwrap();
        assert!(created.machines.capsule_slots().next().unwrap().2);
        drop(created);
        // The real lobby host and guest BOTH restore through the wire save path.
        let mut host = crate::save::prepare_lobby_game(&image, materials.clone()).unwrap();
        let mut guest = crate::save::prepare_lobby_game(&image, materials).unwrap();
        let cargo_regions = host.machines.simulation_regions(&host.world).len();
        host.prepare_multiplayer_landings(0, 4).unwrap();
        guest.prepare_multiplayer_landings(3, 4).unwrap();
        let host_slots: Vec<_> = host.machines.capsule_slots().collect();
        let guest_slots: Vec<_> = guest.machines.capsule_slots().collect();
        assert_eq!(host_slots, guest_slots);
        // The serialized machine component and edited terrain hash used by lockstep agree.
        assert_eq!(bincode::serialize(&host.machines.save_state()).unwrap(), bincode::serialize(&guest.machines.save_state()).unwrap());
        let edited = |game: &Game| {
            let mut h = vi_core::determinism::StateHasher::new();
            game.world.visit_edits(|index, cells| { h.write_u32(index); h.write_bytes(&cells); });
            h.finish()
        };
        assert_eq!(edited(&host), edited(&guest));
        let tool_hash = |game: &Game| { let mut h = vi_core::determinism::StateHasher::new(); game.tools.hash_state(&mut h, true, true); h.finish() };
        assert_eq!(tool_hash(&host), tool_hash(&guest));
        assert_eq!(host_slots.len(), 4);
        assert_eq!(host.machines.simulation_regions(&host.world).len(), cargo_regions,
            "passenger-only pods must not generate extra production-active regions");
        let table = host.research_table().unwrap();
        let table_guest = guest.research_table().unwrap();
        assert!(table.0.abs_diff_eq(table_guest.0, 1e-4));
        let pad_center = host_slots.iter().map(|slot| slot.0).sum::<Vec3>() / 4.0;
        let up = host.world.up_at(table.0);
        let horizontal = (table.0 - pad_center) - up * (table.0 - pad_center).dot(up);
        assert!(horizontal.length() < 2.0 * VPM, "table must be at the shared centre");
        assert!(host_slots.iter().all(|slot| slot.2));
        assert_eq!(host.machines.launch_site_colliders().count(), 0, "no phantom capsule hulls on the landing pads");
        assert_eq!(host.machines.model_placements(0.0).filter(|m| m.placement.kind == vi_machines::MachineKind::Platform).count(), 4);
        assert!(host.player.feet.distance(guest.player.feet) > 3.0 * VPM);
        assert_eq!(host.tutorial.step, crate::tutorial::Step::Complete);
        assert_eq!(guest.tutorial.step, crate::tutorial::Step::Complete);
        for (i, a) in host_slots.iter().enumerate() {
            for b in &host_slots[i+1..] { assert!(a.0.distance(b.0) > 4.0 * VPM); }
        }
        // The real model list contains four flying capsules but no visible local avatar.
        let models = host.model_instances();
        assert_eq!(models.iter().filter(|m| m.asset.animation_index("landing_open").is_some()).count(), 4);
        assert!(models.iter().all(|m| m.layer != vi_render::ModelLayer::Player));
        let capsule = host.multiplayer_entry_poses().next().unwrap().1;
        let floor = capsule.origin + capsule.rotation * Vec3::Y * (crate::tutorial::CAPSULE_FLOOR_M * VPM);
        assert!(host.player.feet.abs_diff_eq(floor, 1e-4));
        assert!(host.player.feet.distance(host_slots[0].0) > 30.0 * VPM);
        let camera = host.render_camera();
        assert!(camera.position.distance(capsule.origin) > 5.0 * VPM);
        assert!(camera.forward.dot((capsule.origin - camera.position).normalize()) > 0.9);
        host.set_arrival_visible(false);
        host.update_multiplayer_arrival(20.0);
        assert_eq!(host.local_arrival_elapsed(), Some(0.0));
        host.set_arrival_visible(true);
        host.update_multiplayer_arrival(crate::tutorial::LANDING_END_S);
        assert!(host.local_arrival_elapsed().is_none());
        assert!(host.player.feet.abs_diff_eq(host_slots[0].0 + host_slots[0].1 * Vec3::new(0.0, 0.05, 2.0) * VPM, 1e-4));
        assert!(!host.machines.capsule_slots().next().unwrap().2);
        assert!(host.machines.capsule_slots().skip(1).all(|s| s.2));
        let primary_colliders = host.machines.launch_site_colliders().count();
        assert!(primary_colliders > 0);
        #[cfg(vi_eos)] assert!(host.remote_arrival_hidden(1, None)); // no first cosmetic packet yet
        host.machines.finish_actor_capsule_descent(1);
        assert_eq!(host.machines.launch_site_colliders().count(), primary_colliders * 2);
        #[cfg(vi_eos)] {
            assert!(host.remote_arrival_hidden(1, Some(9.9))); // sender still inside
            assert!(!host.remote_arrival_hidden(1, None));
        }
        // Auxiliary passenger capsules are open and solid but never collect or sell cargo.
        let hull = |slot: (Vec3, glam::Quat, bool)| (slot.0 + slot.1 * Vec3::Y * (1.5 * VPM)).floor().as_ivec3();
        let primary = hull(host_slots[0]);
        let passenger = hull(host_slots[1]);
        let material = host.machines.rocket().unwrap().requirements[0].material;
        assert!(host.machines.is_rocket_cell(primary));
        assert!(!host.machines.is_rocket_cell(passenger));
        assert!(host.machines.order_open()); // another arrival cannot block shared rewards
        assert_eq!(host.machines.load_rocket_at(host.world.materials(), passenger, material, 1), 0);
        assert_eq!(host.machines.load_rocket_at(host.world.materials(), primary, material, 1), 1);
        // A real save image round trip keeps all slots, their arrival states and no lesson.
        let slots: Vec<_> = host.machines.capsule_slots().collect();
        let (_, header, state) = host.begin_save(std::path::Path::new("")).unwrap().try_finish().unwrap().ok().unwrap();
        let checkpoint = crate::save::encode(&header, &state).unwrap();
        let mut resumed = crate::save::prepare_lobby_game(&checkpoint, host.materials.clone()).unwrap();
        assert_eq!(resumed.machines.capsule_slots().collect::<Vec<_>>(), slots);
        assert!(!resumed.machines.is_rocket_cell(passenger));
        assert_eq!(resumed.machines.load_rocket_at(resumed.world.materials(), passenger, material, 1), 0);
        resumed.prepare_multiplayer_landings(0, 4).unwrap();
        assert!(resumed.local_arrival_elapsed().is_none());
        assert_eq!(resumed.machines.capsule_slots().count(), 4);
    }

    #[test]
    fn multiplayer_tutorial_is_personal_optional_and_never_skips_landing() {
        use crate::tutorial::Step;
        let materials = load_materials();
        let (_, image) = crate::save::create_lobby_world(load_config(640), materials.clone(), true).unwrap();
        let mut host = crate::save::prepare_lobby_game(&image, materials.clone()).unwrap();
        let mut guest = crate::save::prepare_lobby_game(&image, materials.clone()).unwrap();
        host.prepare_multiplayer_landings(0, 2).unwrap();
        guest.prepare_multiplayer_landings(1, 2).unwrap();
        assert_eq!(host.tutorial.step, Step::FindResource);
        assert_eq!(guest.tutorial.step, Step::FindResource);
        assert!(host.arriving() && guest.arriving());
        host.skip_tutorial();
        assert_eq!(host.tutorial.step, Step::Complete);
        assert_eq!(guest.tutorial.step, Step::FindResource);
        assert!(host.arriving());
        assert!(host.machines.capsule_slots().next().unwrap().2);
        host.update_multiplayer_arrival(crate::tutorial::LANDING_END_S);
        assert!(!host.arriving());
        host.machines.finish_actor_capsule_descent(1);
        let (_, header, state) = host.begin_save(std::path::Path::new("")).unwrap().try_finish().unwrap().ok().unwrap();
        let checkpoint = crate::save::encode(&header, &state).unwrap();
        let mut returning = crate::save::prepare_lobby_game(&checkpoint, materials.clone()).unwrap();
        returning.prepare_multiplayer_landings(0, 2).unwrap();
        assert_eq!(returning.tutorial.step, Step::Complete);
        let mut returning_guest = crate::save::prepare_lobby_game(&checkpoint, materials.clone()).unwrap();
        returning_guest.prepare_multiplayer_landings(1, 2).unwrap();
        assert_eq!(returning_guest.tutorial.step, Step::Complete);
        returning_guest.prepare_multiplayer_landings(2, 3).unwrap();
        assert_eq!(returning_guest.tutorial.step, Step::FindResource);
        assert!(returning_guest.arriving());
        // Turning the host option off rewrites only the lobby image and does not land any actor.
        let disabled = crate::save::create_lobby_world(load_config(640), materials.clone(), false).unwrap().1;
        for actor in 0..2 {
            let mut game = crate::save::prepare_lobby_game(&disabled, materials.clone()).unwrap();
            game.prepare_multiplayer_landings(actor, 2).unwrap();
            assert_eq!(game.multiplayer_tutorial_enabled, Some(false));
            assert_eq!(game.tutorial.step, Step::Complete);
            assert!(game.arriving());
            assert!(game.machines.capsule_slots().all(|slot| slot.2));
        }
    }

    #[test]
    fn multiplayer_landing_extends_roster_without_duplicate_slots() {
        let mut game = Game::new(load_config(640), load_materials()).unwrap();
        game.install_multiplayer_starting_capsule(false);
        game.prepare_multiplayer_landings(0, 1).unwrap();
        game.update_multiplayer_arrival(crate::tutorial::LANDING_END_S);
        let first = game.machines.capsule_slots().next().unwrap();
        game.prepare_multiplayer_landings(1, 2).unwrap();
        assert_eq!(game.machines.capsule_slots().count(), 2);
        assert_eq!(game.machines.capsule_slots().next().unwrap(), first);
        assert!(!first.2);
        assert_eq!(game.local_arrival_elapsed(), Some(-1.0));
        game.update_multiplayer_arrival(crate::tutorial::LANDING_END_S + 1.0);
        assert!(game.machines.capsule_slots().all(|s| !s.2));
        game.prepare_multiplayer_landings(2, 3).unwrap();
        assert_eq!(game.machines.capsule_slots().count(), 3);
        assert_eq!(game.local_arrival_elapsed(), Some(-2.0));
        game.prepare_multiplayer_landings(3, 4).unwrap();
        assert_eq!(game.machines.capsule_slots().count(), 4);
        assert_eq!(game.local_arrival_elapsed(), Some(-3.0));
    }

    #[test]
    fn multiplayer_legacy_rocket_remains_the_single_trading_ship() {
        let mut game = Game::new(load_config(640), load_materials()).unwrap();
        game.install_launch_site();
        let rocket = game.machines.rocket_placement().unwrap();
        assert!(game.machines.capsule_slots().next().is_none());
        game.machines.finish_actor_capsule_descent(0);
        assert_eq!(game.machines.rocket().unwrap().phase, vi_machines::RocketPhase::Loading);
        game.prepare_multiplayer_landings(0, 1).unwrap();
        assert_eq!(game.machines.rocket_placement().unwrap(), rocket);
        let (origin, rotation, _) = game.machines.capsule_slots().next().unwrap();
        game.update_multiplayer_arrival(crate::tutorial::LANDING_END_S);
        let passenger = (origin + rotation * Vec3::Y * (1.5 * VPM)).floor().as_ivec3();
        assert!(!game.machines.is_rocket_cell(passenger));
        assert!(game.machines.order_open());
    }

    #[test]
    fn skipping_tutorial_during_descent_lands_the_capsule() {
        use crate::tutorial::Step;
        use vi_machines::RocketPhase;
        let mut game = Game::new(load_config(640), load_materials()).unwrap();
        game.install_starting_capsule();
        assert_eq!(game.machines.rocket().unwrap().phase, RocketPhase::Arrival);
        game.skip_tutorial();
        assert_eq!(game.tutorial.step, Step::Complete);
        assert_eq!(game.machines.rocket().unwrap().phase, RocketPhase::Loading);
        assert!(game.tutorial.descent_height().is_none());
    }

    fn flying_game() -> Game {
        let mut game = Game::new(load_config(96), load_materials()).unwrap();
        game.player.noclip = true;
        game.paused = true;
        game
    }

    #[test]
    fn airborne_audio_crosses_empty_space_and_tracks_voxel_and_model_walls() {
        use crate::acoustics::path;
        use vi_machines::{MachineKind, Placement};
        let mut config = load_config(96);
        config.margin_voxels = 500;
        let mut game = Game::new(config, load_materials()).unwrap();
        game.player.feet = game.world.center() + Vec3::Y * 180.;
        game.player.grounded = false;
        let eye = game.player.eye(&game.world);
        let mid = eye + Vec3::X * (5. * VPM);
        let source = eye + Vec3::X * (10. * VPM);
        let open = path(&game, source);
        assert!(!open.blocked && open.gain > 0.);
        let stone = game.materials.require("basalt").unwrap();
        for material in [stone, vi_core::AIR] {
            for y in -2..=2 {
                game.world.set_quiet(mid.floor().as_ivec3() + glam::IVec3::Y * y, material);
            }
            let current = path(&game, source);
            assert_eq!(current.blocked, material == stone);
            assert!(current.gain > 0. && current.gain <= open.gain);
        }
        let placement = Placement::new(MachineKind::Compressor, mid - Vec3::Y, glam::Quat::from_rotation_y(0.35));
        game.machines.place(&mut game.world, placement).unwrap();
        let model = path(&game, source);
        assert!(model.blocked && model.gain < open.gain);
    }

    #[test]
    fn operator_controls_both_excavators_without_moving_player_or_holding_primary() {
        use vi_machines::{MachineKind, Placement};
        for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
            let mut config = load_config(96);
            config.margin_voxels = 500;
            let mut game = Game::new(config, load_materials()).unwrap();
            game.player.noclip = true;
            game.paused = true;
            let origin = game.world.center() + Vec3::Y * 140.0;
            let id = game.machines.place(&mut game.world, Placement::new(kind, origin, glam::Quat::IDENTITY)).unwrap();
            let edge = kind.size_m(kind.default_length_m()).z * 0.5 * VPM;
            game.camera_override = Some(Camera { position: origin + Vec3::Y * 15.0 + Vec3::Z * (edge + 20.0),
                forward: -Vec3::Z, up: Vec3::Y, fov_y: 1.0 });
            game.refresh_target();
            assert_eq!(game.aimed_rig(), Some(id));
            assert!(game.toggle_rig());
            game.camera_override = None;
            game.paused = false;
            let feet = game.player.feet;
            let initial = game.controlled_rig().unwrap();
            let mut input = FrameInput::default();
            input.movement.right = 1.0;
            input.movement.forward = -1.0;
            input.movement.jump = true;
            game.update(1.0 / SIM_HZ, &input).unwrap();
            let raised = game.controlled_rig().unwrap();
            assert_ne!(raised.yaw, initial.yaw);
            assert!(raised.radius_m < initial.radius_m);
            assert!(raised.depth_m < initial.depth_m);

            input.movement.right = 0.0;
            input.movement.forward = 1.0;
            input.movement.jump = false;
            input.movement.crouch = true;
            game.update(1.0 / SIM_HZ, &input).unwrap();
            let lowered = game.controlled_rig().unwrap();
            assert!(lowered.depth_m > raised.depth_m);
            assert!(lowered.radius_m > raised.radius_m);
            assert_eq!(game.player.feet, feet);
            assert!(game.view_camera().position.is_finite());
            assert!(game.toggle_rig());
            assert!(game.controlled_rig().is_none());
        }
    }

    #[test]
    fn excavator_wheel_player_collision_follows_the_live_pose_in_both_sizes() {
        use vi_machines::{MachineKind, Placement, RigControl};
        for kind in [MachineKind::Excavator, MachineKind::MiniExcavator] {
            let mut config = load_config(96);
            config.margin_voxels = 520;
            let mut game = Game::new(config, load_materials()).unwrap();
            let origin = game.world.center() + Vec3::Y * 140.0;
            let id = game.machines.place(&mut game.world, Placement::new(kind, origin, glam::Quat::IDENTITY)).unwrap();
            let wheels: Vec<_> = game.machines.excavator_wheel_colliders().collect();
            assert_eq!(wheels.len(), 2);
            assert_eq!(game.machines.model_colliders().count(), 1, "wheel must not become a machine obstacle");
            let wheel = wheels[0];
            let up = game.world.up_at(wheel.center);
            let radial = (up - wheel.axis * up.dot(wheel.axis)).normalize();
            let feet = wheel.center + radial * (wheel.radius + 0.1);
            game.refresh_player_colliders_at(feet);
            assert!(game.player.can_stand_at(&game.world, feet), "{kind:?} must support player at the solid wheel top");
            assert!(!game.player.can_stand_at(&game.world, feet - radial), "{kind:?} must obstruct standing inside its body");
            for _ in 0..15 {
                assert!(game.machines.control_rig(id, RigControl { turn: 1, vertical: 1, ..Default::default() }));
                game.machines.tick(&mut game.world);
            }
            let pose = game.machines.rig_pose(id).unwrap();
            let live = game.machines.excavator_wheel_colliders().next().unwrap();
            assert!(live.center.distance(wheel.center) > 2.0);
            assert!(live.axis.abs_diff_eq(pose.rotation * glam::Quat::from_rotation_y(pose.yaw) * Vec3::X, 1e-5));
            assert!(live.radius == wheel.radius && live.half_height == wheel.half_height);
            let up = game.world.up_at(live.center);
            let radial = (up - live.axis * up.dot(live.axis)).normalize();
            let feet = live.center + radial * (live.radius + 0.1);
            game.refresh_player_colliders_at(feet);
            assert!(game.player.can_stand_at(&game.world, feet), "{kind:?} collision must move with the wheel");
        }
    }

    #[test]
    fn both_round_drill_shafts_fit_the_standing_player() {
        let mut game = flying_game();
        game.player.noclip = false;
        let origin = game.world.center().floor() + Vec3::Y * 170.0;
        let hull = game.materials.require("machine_hull").unwrap();
        let rotation = glam::Quat::from_rotation_y(0.38);
        for x in -40..=40 {
            for z in -40..=40 {
                game.world.set(origin.as_ivec3() + glam::IVec3::new(x, -41, z), hull);
            }
        }
        game.machines.place(&mut game.world, vi_machines::Placement::new(vi_machines::MachineKind::Drill, origin, rotation)).unwrap();
        for _ in 0..8 {
            game.machines.tick(&mut game.world);
        }
        game.refresh_player_colliders();
        for offset in vi_machines::DRILL_HEAD_OFFSETS_M {
            let axis = origin + rotation * offset * vi_core::units::VOXELS_PER_METRE;
            let feet = axis - Vec3::Y * 39.8;
            assert!(game.player.can_stand_at(&game.world, feet));
            for i in 0..16 {
                let dir = glam::Quat::from_rotation_y(i as f32 * std::f32::consts::TAU / 16.0) * Vec3::X;
                let wall = (0..=30).find(|j| {
                    let cell = (axis - Vec3::Y * 20.0 + dir * (*j as f32 * 0.5)).floor().as_ivec3();
                    game.world.get(cell) == hull
                });
                assert!(matches!(wall, Some(17..=25)), "ray {i}: {wall:?}");
            }
        }
    }

    #[test]
    fn idle_ground_drill_renders_one_animated_rig_and_its_depot() {
        let mut game = flying_game();
        let placement = vi_machines::Placement::new(vi_machines::MachineKind::Drill, game.world.center(), glam::Quat::IDENTITY);
        game.machines.place(&mut game.world, placement).unwrap();
        let models = game.authored_model_instances();
        assert_eq!(models.len(), 2);
        let animated: Vec<_> = models.iter().filter(|model| model.animation.is_some()).collect();
        assert_eq!(animated.len(), 1);
        assert!(animated.iter().all(|model| model.looping));
        let expected_scale = vi_machines::DRILL_MODEL_SCALE * vi_core::units::VOXELS_PER_METRE;
        assert!(animated.iter().all(|model| (model.transform.x_axis.truncate().length() - expected_scale).abs() < 1e-4));
        let ports = game.machines.rail_ports();
        assert_eq!(ports.len(), 1);
        assert_eq!(ports[0].kind, vi_machines::PortKind::Output);
        let depot = game.rail_models.depot_instance(ports[0].anchor);
        assert!(models.iter().any(|model| std::sync::Arc::ptr_eq(&model.asset, &depot.asset) && model.transform == depot.transform));
        assert!(game.machines.visuals_with_models(0.0).is_empty());
    }

    #[test]
    fn warehouse_uses_one_model_and_direct_ports() {
        let mut game = flying_game();
        let placement = vi_machines::Placement::new(vi_machines::MachineKind::Container, game.world.center(), glam::Quat::IDENTITY);
        game.machines.place(&mut game.world, placement).unwrap();
        let preview = game.machine_models.preview(placement).unwrap();
        let models = game.authored_model_instances();
        assert_eq!(models.len(), 1);
        assert!(std::sync::Arc::ptr_eq(&models[0].asset, &preview.asset));
        assert_eq!(models[0].transform, preview.transform);
        assert!(game.machines.visuals_with_models(0.0).is_empty());
        assert_eq!(game.machines.model_colliders().count(), 1);
        let ports = game.machines.rail_ports();
        assert_eq!(ports.len(), 2);
        for port in ports {
            assert!(!port.depot);
            let local = preview.transform.inverse().transform_point3(port.anchor.position);
            let (panel_z, opening_middle) = if port.kind == vi_machines::PortKind::Input { (-2.007, 0.948) } else { (2.079, 0.879) };
            assert!(local.x.abs() < 0.001 && (local.z - panel_z).abs() < 0.001);
            assert!((local.y - 0.915).abs() < 0.001);
            assert!((local.y - opening_middle).abs() < 0.04, "rail axis must be centred within half a voxel of the authored opening: {local:?}");
        }
    }

    #[test]
    fn compressor_renders_its_glb_and_one_input_with_an_oriented_collider() {
        let mut game = flying_game();
        let before = game.object_instances().len();
        let placement = vi_machines::Placement::new(vi_machines::MachineKind::Compressor, game.world.center(), glam::Quat::IDENTITY);
        let inside = (placement.origin + Vec3::Y * vi_core::units::VOXELS_PER_METRE).floor().as_ivec3();
        let original = game.world.get(inside);
        assert_eq!(game.world.materials().get(original).state, vi_core::MaterialState::Solid);
        let id = game.machines.place(&mut game.world, placement).unwrap();
        assert!(game.machines.visuals(0.0).is_empty(), "compressor has procedural visuals");
        assert!(game.machines.visuals_with_models(0.0).is_empty());
        assert_eq!(game.object_instances().len(), before, "compressor adds an object box");
        let models = game.authored_model_instances();
        assert_eq!(models.len(), 2, "compressor needs its body and one input");
        let ports = game.machines.rail_ports();
        assert_eq!(ports.len(), 1);
        assert_eq!(ports[0].kind, vi_machines::PortKind::Input);
        let depot = game.rail_models.depot_instance(ports[0].anchor);
        assert!(models.iter().any(|model| std::sync::Arc::ptr_eq(&model.asset, &depot.asset) && model.transform == depot.transform));
        assert_eq!(game.world.get(inside), original);
        assert_eq!(game.machines.model_colliders().count(), 1);
        assert!(game.machines.remove_by_id(&mut game.world, id));
        assert_eq!(game.world.get(inside), original);
    }

    #[test]
    fn drill_preview_follows_the_ground_rules() {
        let mut game = flying_game();
        game.tools.tool = Tool::Build(vi_machines::MachineKind::Drill);
        let surface = game.world.center() + Vec3::Y * game.world.generator().surface_radius(Vec3::Y);
        let aim_at = |game: &mut Game, point: Vec3| {
            game.target = Some(RayHit { cell: point.floor().as_ivec3(), normal: glam::IVec3::Y, point, distance: 10.0, material: vi_core::AIR });
        };
        // The rig is larger than the natural terrain's roughness allows: level a patch under it.
        let regolith = game.materials.require("regolith").unwrap();
        let level = surface.floor().as_ivec3();
        let reach = (5.0 * vi_core::units::VOXELS_PER_METRE) as i32;
        for z in -reach..=reach {
            for x in -reach..=reach {
                for y in -30..60 {
                    game.world.set(level + glam::IVec3::new(x, y, z), if y < 0 { regolith } else { vi_core::AIR });
                }
            }
        }
        aim_at(&mut game, surface);
        assert!(game.preview().unwrap().valid, "a rig resting on the ground");
        // A metre above the ground its base hangs in the air, and autolift never lowers it.
        aim_at(&mut game, surface + Vec3::Y * vi_core::units::VOXELS_PER_METRE);
        assert!(!game.preview().unwrap().valid);
        assert!(game.scene_params(false).preview.is_none());
        assert!(game.authored_model_instances().iter().any(|m| m.build.is_some_and(|b| b.height < 0.0)));
        // A six-metre shelf buries more than 30% of the rig.
        let centre = surface.floor().as_ivec3();
        let (shelf, half) = ((6.0 * VPM) as i32, (4.0 * VPM) as i32);
        for z in -half..=half {
            for x in -half..=half {
                for y in -30..shelf {
                    game.world.set(centre + glam::IVec3::new(x, y, z), regolith);
                }
            }
        }
        aim_at(&mut game, surface);
        assert!(game.build_plan().unwrap().lift_m > 0.5, "autolift ignored the shelf");
        assert!(game.preview().unwrap().valid);
    }

    #[test]
    fn a_new_press_does_not_move_through_the_preceding_stall() {
        for frame_dt in [0.025, 0.05, 0.1, 0.5] {
            let mut game = flying_game();
            let from = game.player.feet;
            let held_seconds = 0.002;
            game.update(frame_dt, &FrameInput {
                movement: PlayerInput { forward: 1.0, ..Default::default() },
                movement_timing: Some(MovementTiming { forward: held_seconds, ..Default::default() }),
                ..Default::default()
            }).unwrap();
            let distance_m = (game.player.feet - from).length() * vi_core::units::WORLD_VOXEL_SIZE_M;
            let maximum_m = game.player.config.fly_speed * held_seconds;
            assert!(distance_m <= maximum_m + 0.001,
                "{frame_dt}s frame stretched a {held_seconds}s press to {distance_m}m (limit {maximum_m}m)");
            game.update(1.0 / PHYSICS_HZ, &FrameInput {
                movement: PlayerInput { forward: 1.0, ..Default::default() },
                movement_timing: Some(MovementTiming { forward: held_seconds + 1.0 / PHYSICS_HZ, ..Default::default() }),
                ..Default::default()
            }).unwrap();
            assert!((game.player.feet - from).length() > 0.01,
                "new movement must start by the next physics step");
        }
    }

    #[test]
    fn a_short_walk_after_a_stall_is_not_stretched_either() {
        let mut game = Game::new(load_config(640), load_materials()).unwrap();
        game.paused = true;
        for _ in 0..300 {
            game.player.update(&game.world, &PlayerInput::default(), 1.0 / PHYSICS_HZ);
        }
        assert!(game.player.grounded);
        let from = game.player.feet;
        let up = game.player.up(&game.world);
        game.update(0.1, &FrameInput {
            movement: PlayerInput { forward: 1.0, ..Default::default() },
            movement_timing: Some(MovementTiming { forward: 0.002, ..Default::default() }),
            ..Default::default()
        }).unwrap();
        let offset = game.player.feet - from;
        let horizontal_m = (offset - up * offset.dot(up)).length() * vi_core::units::WORLD_VOXEL_SIZE_M;
        assert!(horizontal_m <= game.player.config.walk_speed * 0.002 + 0.001,
            "short walk moved {horizontal_m}m");
        assert!((game.time - 0.1).abs() < 0.00001, "movement timing must not slow the world clock");
    }

    #[test]
    fn held_input_keeps_its_speed_when_frames_are_slow() {
        let mut timed = flying_game();
        let mut scripted = flying_game();
        let movement = PlayerInput { forward: 1.0, ..Default::default() };
        timed.update(0.1, &FrameInput {
            movement,
            movement_timing: Some(MovementTiming { forward: 1.0, ..Default::default() }),
            ..Default::default()
        }).unwrap();
        scripted.update(0.1, &FrameInput { movement, ..Default::default() }).unwrap();
        assert_eq!(timed.player.feet, scripted.player.feet);
        assert_eq!(timed.time, scripted.time);
    }

    #[test]
    fn a_new_strafe_does_not_interrupt_held_forward_movement() {
        let mut game = flying_game();
        let from = game.player.feet;
        let forward = game.player.view_dir(&game.world);
        let right = game.player.heading.cross(game.player.up(&game.world));
        game.update(0.1, &FrameInput {
            movement: PlayerInput { forward: 1.0, right: 1.0, ..Default::default() },
            movement_timing: Some(MovementTiming { forward: 1.0, right: 0.002, ..Default::default() }),
            ..Default::default()
        }).unwrap();
        let offset_m = (game.player.feet - from) * vi_core::units::WORLD_VOXEL_SIZE_M;
        assert!(offset_m.dot(forward) > game.player.config.fly_speed * 0.07,
            "new strafe interrupted held forward movement: {offset_m:?}");
        assert!(offset_m.dot(right).abs() < game.player.config.fly_speed * 0.002 + 0.002,
            "new strafe was stretched across a whole frame: {offset_m:?}");
    }

    #[test]
    fn a_new_sprint_does_not_interrupt_held_movement_or_repeat_mouse_look() {
        let mut game = flying_game();
        let from = game.player.feet;
        let pitch = game.player.pitch;
        game.update(0.1, &FrameInput {
            movement: PlayerInput { forward: 1.0, sprint: true, look: Vec2::new(0.0, 0.1), ..Default::default() },
            movement_timing: Some(MovementTiming { forward: 1.0, sprint: 0.002, ..Default::default() }),
            ..Default::default()
        }).unwrap();
        let distance_m = (game.player.feet - from).length() * vi_core::units::WORLD_VOXEL_SIZE_M;
        assert!(distance_m > game.player.config.fly_speed * 0.07, "sprint interrupted movement: {distance_m}m");
        assert!(distance_m <= game.player.config.fly_speed * (0.1 + 5.0 * 0.002) + 0.001,
            "sprint was stretched across a whole frame: {distance_m}m");
        assert!((game.player.pitch - (pitch - 0.1)).abs() < 0.00001, "mouse delta was repeated");
    }

    #[test]
    fn release_during_a_stall_does_not_replay_movement_later() {
        let mut game = flying_game();
        game.update(0.05, &FrameInput {
            movement: PlayerInput { forward: 1.0, ..Default::default() },
            ..Default::default()
        }).unwrap();
        let stopped = game.player.feet;
        for frame_dt in [0.5, 0.1, 0.016, 0.05] {
            game.update(frame_dt, &FrameInput {
                movement_timing: Some(MovementTiming::default()),
                ..Default::default()
            }).unwrap();
            assert_eq!(game.player.feet, stopped);
        }
    }
}

#[cfg(debug_assertions)]
#[derive(Default)]
pub(crate) struct Playtime {
    accumulated: std::time::Duration,
    started: Option<Instant>,
}

#[cfg(debug_assertions)]
impl Playtime {
    pub(crate) fn from_elapsed(accumulated: std::time::Duration) -> Self {
        Self { accumulated, started: None }
    }

    pub(crate) fn set_running(&mut self, running: bool, now: Instant) {
        if running {
            self.started.get_or_insert(now);
        } else if let Some(started) = self.started.take() {
            self.accumulated += now.saturating_duration_since(started);
        }
    }

    pub(crate) fn elapsed(&self, now: Instant) -> std::time::Duration {
        self.accumulated + self.started.map_or(std::time::Duration::ZERO, |started| {
            now.saturating_duration_since(started)
        })
    }
}

// Debug teleport geometry checks are separate from lockstep world mutation.
#[cfg(any(debug_assertions, test))]
fn debug_point_in_world(feet: Vec3, size: f32) -> bool {
    feet.is_finite() && size.is_finite() && size > 0.0
        && !feet.cmplt(Vec3::ZERO).any() && !feet.cmpge(Vec3::splat(size)).any()
}

#[cfg(any(debug_assertions, test))]
fn debug_body_in_world(feet: Vec3, up: Vec3, height: f32, radius: f32, size: f32) -> bool {
    if !debug_point_in_world(feet, size) || !up.is_finite() || up.length_squared() < 0.5 { return false; }
    let top = feet + up * height;
    let padding = Vec3::splat(radius);
    let lo = feet.min(top) - padding;
    let hi = feet.max(top) + padding;
    lo.is_finite() && hi.is_finite() && !lo.cmplt(Vec3::ZERO).any() && !hi.cmpge(Vec3::splat(size)).any()
}

#[cfg(any(debug_assertions, test))]
fn debug_near_candidates(origin: Vec3, heading: Vec3, up: Vec3, vpm: f32) -> Vec<Vec3> {
    // At least two metres apart, never exactly on top of the destination
    // player. Search a small ring of tangent offsets and supported elevations.
    if !origin.is_finite() || !heading.is_finite() || !up.is_finite()
        || up.length_squared() < 0.5 || !vpm.is_finite() || vpm <= 0.0 { return Vec::new(); }
    let forward = (heading - up * heading.dot(up)).normalize_or(up.any_orthonormal_vector());
    let right = forward.cross(up).normalize_or(up.any_orthonormal_vector());
    let mut candidates = Vec::new();
    for radius in [2.0, 3.0, 4.0] {
        for step in 0..8 {
            let angle = (step as f32) * std::f32::consts::TAU / 8.0;
            let lateral = (right * angle.cos() + forward * angle.sin()) * radius;
            for height in [0.0, 0.25, -0.25, 0.5, -0.5, 1.0, 2.0] {
                candidates.push(origin + (lateral + up * height) * vpm);
            }
        }
    }
    candidates
}

#[cfg(test)]
mod debug_teleport_geometry_tests {
    use super::*;

    #[test]
    fn teleport_coordinates_and_entire_body_stay_in_world_bounds() {
        assert!(debug_point_in_world(Vec3::splat(10.0), 100.0));
        assert!(!debug_point_in_world(Vec3::splat(f32::NAN), 100.0));
        assert!(!debug_point_in_world(Vec3::new(-1.0, 10.0, 10.0), 100.0));
        assert!(!debug_point_in_world(Vec3::splat(100.0), 100.0));
        assert!(debug_body_in_world(Vec3::splat(10.0), Vec3::Y, 20.0, 2.0, 100.0));
        assert!(!debug_body_in_world(Vec3::new(10.0, 90.0, 10.0), Vec3::Y, 20.0, 2.0, 100.0));
        assert!(!debug_body_in_world(Vec3::splat(0.5), Vec3::Y, 20.0, 2.0, 100.0));
    }

    #[test]
    fn near_player_candidates_never_overlap_destination_and_are_bounded() {
        let origin = Vec3::new(50.0, 50.0, 50.0);
        let candidates = debug_near_candidates(origin, Vec3::Z, Vec3::Y, 10.0);
        assert!(!candidates.is_empty() && candidates.len() <= 168);
        for feet in candidates {
            let delta = feet - origin;
            assert!(Vec2::new(delta.x, delta.z).length() >= 19.99);
            assert!(delta.length() <= 46.0);
        }
        assert!(debug_near_candidates(origin, Vec3::Z, Vec3::ZERO, 10.0).is_empty());
    }
}

/// Window-independent game state shared by the interactive app and offscreen captures.
pub struct Game {
    pub build_menu_open: bool,
    operator: Option<rig_control::Operator>,
    /// Independent playthrough identity and display name, unrelated to the generation seed.
    pub save_id: crate::save::SaveId,
    pub save_name: String,
    pub save_created_unix: u64,
    #[cfg(debug_assertions)]
    pub(crate) playtime: Playtime,
    #[cfg(not(debug_assertions))]
    pub(crate) saved_playtime_ms: Option<u64>,
    pub legacy_save_source: Option<std::path::PathBuf>,
    pub config: WorldConfig,
    world_rules_pending: Option<vi_core::config::WorldRules>,
    world_rules_target: Option<vi_core::config::WorldRules>,
    pub graphics_backend: GraphicsBackend,
    pub graphics: crate::graphics::GraphicsSettings,
    pub materials: Arc<MaterialRegistry>,
    pub world: VoxelWorld,
    pub spawn: Spawn,
    pub sim: GranularSim,
    pub sim_budget: Option<SimBudget>,
    pub machines: MachineSystem,
    pub player: Player,
    /// F5 view: the camera floats behind the player and their body is drawn.
    pub third_person: bool,
    /// Third-person orbit view: the camera is centred on the body and the mouse turns it round
    /// the body, which turns to face its movement instead of the view. Only with `third_person`.
    pub orbit_camera: bool,
    pub scene: crate::scene_ecs::Scene,
    tool_palette: ToolPalette,
    box_models: vi_render::BoxModels,
    /// 0..1 smoothed "tool in use" state that raises the first-person hands.
    arm_work: f32,
    viewmodel_work: f32,
    hand_swing: tool_model::SwingPose,
    pub tools: Toolbelt,
    /// Voxel under the crosshair.
    pub target: Option<RayHit>,
    pub paused: bool,
    /// Fixed camera for scripted captures; `None` follows the player.
    pub camera_override: Option<Camera>,
    #[cfg(any(debug_assertions, test))]
    pub cataclysm: Option<crate::cataclysm::Cataclysm>,
    /// Tool models drawn free-standing for captures: frame and what is held.
    pub showcase: Vec<(Basis, HeldTool)>,
    machine_models: crate::machine_models::MachineModels,
    rail_models: crate::rail_models::RailModels,
    /// Seconds since start.
    pub time: f32,
    pub tutorial: crate::tutorial::Tutorial,
    tutorial_pending: Option<(crate::tutorial::Step, crate::tutorial::Step)>,
    pub(crate) multiplayer_tutorial_enabled: Option<bool>,
    multiplayer_landing: Option<crate::tutorial::MultiplayerLanding>,
    arrival_visible: bool,
    shared_research_table: Option<(Vec3, glam::Quat)>,
    /// Optional material outline requested by a game system outside the tutorial.
    voxel_highlight: Option<vi_core::MaterialId>,
    /// Smoothed exposure of the view, advanced by [`Game::update_exposure`] once per frame.
    eye: crate::exposure::EyeAdaptation,
    /// Simulation ticks executed since start; the HUD derives TPS from its growth.
    pub tick_count: u64,
    physics_acc: f32,
    sim_acc: f32,
    presentation: crate::presentation::Presentation,
    /// Generator revision last pushed into the moon's gravity field.
    generator_revision: u64,
    /// Clicks waiting for the next simulation tick.
    primary_latched: bool,
    secondary_latched: bool,
    /// Released selection, retained until a simulation tick accepts it.
    remove_latched: Option<u32>,
    /// E was pressed on a rock fragment (take or put down); consumed by the next tool tick.
    carry_pending: bool,
    /// Whole blocks on the grid captured when F was pressed.
    remove_zone: Option<(u32, vi_machines::Obb, f32)>,
    rail_remove_zone: Option<(crate::rail_build::RailRemoval, f32)>,
    worker: Option<SimWorker>,
    #[cfg(vi_eos)]
    network: Option<crate::lobby_transfer::GameSession>,
    background_active: Vec<u32>,
    /// Grains in flight in the simulated world, as of the last finished worker tick.
    background_grains: usize,
    /// Fraction of the moon's mass to ship off on the next worker tick (debug key).
    debug_ship_pending: Option<f64>,
    /// The rocket is to launch on the next worker tick (debug key).
    debug_send_rocket: bool,
    /// Grant all upgrades and unlock buildings on the next simulation tick (debug key).
    debug_grant_progression_pending: bool,
    reward_toggles_pending: Vec<(u32, usize)>,
    reward_pickups_pending: Vec<u64>,
    pub rocket_menu_open: bool,
    pub research_menu_open: bool,
    pub drone_menu_open: bool,
    pub machine_menu_cell: Option<glam::IVec3>,
    pub rail_depot_menu: Option<vi_machines::rail::RailEndpoint>,
    inventory_actions_pending: Vec<crate::tools::InventoryAction>,
    pub flashlight: bool,
    pub reward_reveal: Vec<String>,
    pub reward_reveal_started: std::time::Instant,
    /// Random meteor falls; advances with the simulation.
    pub meteors: MeteorSystem,
    pub background_tick_ms: f32,
    /// Simulation tick timings not yet consumed by the profiler; capped so an idle profiler
    /// cannot grow it.
    pub sim_timing_log: Vec<SimTimings>,
    /// Milliseconds spent applying worker results to the render world since last taken.
    pub world_apply_ms: f32,
    pub background_ticks: u64,
    /// Loading-screen warm-up of this world's renderer; `None` when it did not run.
    pub warmup: Option<crate::warmup::WarmupInfo>,
    /// F6 recording in progress (debug builds only).
    #[cfg(any(debug_assertions, test))]
    pub recorder: Option<crate::recording::Recorder>,
    /// Enabled only by offscreen profiling; includes collider setup and player integration.
    #[cfg(any(debug_assertions, test))]
    pub profile_physics: bool,
    #[cfg(any(debug_assertions, test))]
    pub physics_ms: f32,
}

impl Game {
    pub fn new(config: WorldConfig, materials: Arc<MaterialRegistry>) -> Result<Self> {
        let world_config = config.clone();
        let (mut world, stats) = VoxelWorld::generate(&config, materials.clone())?;
        log::info!(
            "moon R={} generated in {:.2}s: {} surface / {} procedural / {} uniform regions, {} MiB",
            config.radius_voxels,
            stats.seconds,
            stats.surface_chunks,
            stats.procedural_chunks,
            stats.uniform_chunks,
            world.heap_bytes() / (1024 * 1024)
        );
        let spawn = Spawn::new(&world, world.generator().spawn_direction());
        world
            .body_mut()
            .set_initial_sky(spawn.sky.earth_dir, spawn.sky.sun_dir);
        let player_config = PlayerConfig::default();
        let player = Player::new(spawn.feet, spawn.frame.north, player_config);
        let sim = GranularSim::new(&world);
        let machines = MachineSystem::new(&materials)?;
        let mut tools = Toolbelt::new();
        let progression = machines.progression().clone();
        tools.sync_campaign(
            machines.campaign().clone(), progression.tool_strength, progression.backpack_capacity_voxels,
            progression.shovel_capacity_voxels, progression.dynamite_energy,
        );
        let player_model = PlayerModel::new(&materials)?;
        let tool_palette = ToolPalette::new(&materials);
        let box_models = vi_render::BoxModels::new(&materials)?;
        let machine_models = crate::machine_models::MachineModels::new(&materials)?;
        Ok(Self {
            save_id: crate::save::SaveId::new()?,
            save_name: "РќРѕРІР°СЏ Р›СѓРЅР°".into(),
            save_created_unix: crate::save::file_time(),
            #[cfg(debug_assertions)]
            playtime: Playtime::default(),
            #[cfg(not(debug_assertions))]
            saved_playtime_ms: None,
            legacy_save_source: None,
            config: world_config,
            world_rules_pending: None,
            world_rules_target: None,
            graphics_backend: GraphicsBackend::Auto,
            graphics: crate::graphics::GraphicsSettings::default(),
            materials,
            world,
            spawn,
            sim,
            sim_budget: Some(SimBudget::default()),
            machines,
            player,
            third_person: false,
            build_menu_open: false,
            operator: None,
            orbit_camera: false,
            scene: crate::scene_ecs::Scene::new(player_model, spawn.frame.north),
            tool_palette,
            box_models,
            arm_work: 0.0,
            viewmodel_work: 0.0,
            hand_swing: tool_model::SwingPose::default(),
            tools,
            target: None,
            paused: false,
            camera_override: None,
            #[cfg(any(debug_assertions, test))]
            cataclysm: None,
            showcase: Vec::new(),
            machine_models,
            rail_models: crate::rail_models::RailModels::new()?,
            time: 0.0,
            tutorial: crate::tutorial::Tutorial::default(),
            tutorial_pending: None,
            multiplayer_tutorial_enabled: None,
            multiplayer_landing: None,
            arrival_visible: true,
            shared_research_table: None,
            voxel_highlight: None,
            eye: Default::default(),
            tick_count: 0,
            physics_acc: 0.0,
            sim_acc: 0.0,
            presentation: Default::default(),
            generator_revision: u64::MAX,
            primary_latched: false,
            secondary_latched: false,
            remove_latched: None,
            carry_pending: false,
            remove_zone: None,
            rail_remove_zone: None,
            worker: None,
            #[cfg(vi_eos)]
            network: None,
            background_active: Vec::new(),
            background_grains: 0,
            debug_ship_pending: None,
            debug_send_rocket: false,
            debug_grant_progression_pending: false,
            reward_toggles_pending: Vec::new(),
            reward_pickups_pending: Vec::new(),
            rocket_menu_open: false,
            research_menu_open: false,
            drone_menu_open: false,
            machine_menu_cell: None,
            rail_depot_menu: None,
            inventory_actions_pending: Vec::new(),
            flashlight: false, reward_reveal: Vec::new(), reward_reveal_started: std::time::Instant::now(),
            meteors: MeteorSystem::new(progression.meteors, METEOR_SEED),
            background_tick_ms: 0.0,
            sim_timing_log: Vec::new(),
            world_apply_ms: 0.0,
            background_ticks: 0,
            warmup: None,
            #[cfg(any(debug_assertions, test))]
            recorder: None,
            #[cfg(any(debug_assertions, test))]
            profile_physics: false,
            #[cfg(any(debug_assertions, test))]
            physics_ms: 0.0,
        })
    }

    pub fn is_multiplayer(&self) -> bool {
        #[cfg(vi_eos)]
        { return self.network.is_some(); }
        #[cfg(not(vi_eos))]
        { false }
    }

    pub fn desired_world_rules(&self) -> vi_core::config::WorldRules {
        self.world_rules_target.unwrap_or(self.config.rules)
    }

    /// The caller can queue changes only as owner/host. The worker independently accepts them
    /// only from stable actor zero in a canonical network round.
    pub fn queue_world_rules(&mut self, rules: vi_core::config::WorldRules) -> Result<()> {
        anyhow::ensure!(!self.is_multiplayer() || self.is_multiplayer_host(), "Only the world host may change world rules");
        anyhow::ensure!(rules.valid(), "World rule value is outside the permitted range");
        if self.worker.is_none() {
            self.world.set_rules(rules);
            self.config.rules = rules;
            self.world_rules_pending = None;
            self.world_rules_target = None;
        } else {
            self.world_rules_pending = Some(rules);
            self.world_rules_target = Some(rules);
        }
        Ok(())
    }

    /// Shared release/debug command entry point; a missing value queries the current rule.
    pub fn world_rule_command(&mut self, line: &str) -> Option<String> {
        let mut words = line.split_whitespace();
        if !words.next()?.eq_ignore_ascii_case("/gamerule") { return None; }
        let mut rules = self.desired_world_rules();
        let Some(name) = words.next() else {
            return Some(format!("doDaylightCycle = {}; dayLength = {:.0} s; simulationRadius = {} m", rules.day_night_cycle,
                rules.day_length(&self.config.physics), rules.simulation_radius_m));
        };
        let value = words.next();
        if words.next().is_some() { return Some("Usage: /gamerule <doDaylightCycle|dayLength|simulationRadius> [value]".into()); }
        let field = name.to_ascii_lowercase();
        let result = match field.as_str() {
            "dodaylightcycle" => {
                if let Some(value) = value {
                    rules.day_night_cycle = match value.to_ascii_lowercase().as_str() { "true" | "on" => true, "false" | "off" => false, _ => return Some("Expected true or false".into()) };
                }
                format!("doDaylightCycle = {}", rules.day_night_cycle)
            },
            "daylength" => {
                if let Some(value) = value {
                    let Ok(seconds) = value.parse::<u32>() else { return Some("Expected day length in seconds".into()); };
                    if !vi_core::config::WorldRules::DAY_LENGTH_RANGE.contains(&seconds) { return Some("Day length must be 10–86400 seconds".into()); }
                    rules.day_length_s = Some(seconds);
                }
                format!("dayLength = {:.0} s", rules.day_length(&self.config.physics))
            },
            "simulationradius" => {
                if let Some(value) = value {
                    let Ok(metres) = value.parse::<u32>() else { return Some("Expected simulation radius in metres".into()); };
                    if !vi_core::config::WorldRules::SIMULATION_RADIUS_RANGE.contains(&metres) { return Some("Simulation radius must be 1–250 metres".into()); }
                    rules.simulation_radius_m = metres;
                }
                format!("simulationRadius = {} m", rules.simulation_radius_m)
            },
            _ => return Some("Unknown rule; /gamerule lists valid rules".into()),
        };
        if value.is_some() {
            if let Err(error) = self.queue_world_rules(rules) { return Some(error.to_string()); }
            Some(format!("{result} (world rule updated or queued for next tick)"))
        } else { Some(result) }
    }

    /// Research and equipment tiers are properties of the world, not the actor.
    pub(crate) fn world_campaign(&self) -> &vi_machines::CampaignProgress {
        self.machines.campaign()
    }

    pub fn is_multiplayer_host(&self) -> bool {
        #[cfg(vi_eos)]
        { return self.network.as_ref().is_some_and(|session| session.local_actor == 0); }
        #[cfg(not(vi_eos))]
        { false }
    }

    pub fn can_save_world(&self) -> bool {
        !self.is_multiplayer() || self.is_multiplayer_host()
    }

    /// The host checkpoints immediately when a canonical roster change removes
    /// a participant, even if the remaining players keep playing.
    pub(crate) fn take_multiplayer_roster_changed(&mut self) -> bool {
        #[cfg(vi_eos)]
        if let Some(session) = &mut self.network {
            if session.local_actor == 0 { return session.take_roster_changed(); }
        }
        false
    }

    #[cfg(vi_eos)]
    pub(crate) fn set_multiplayer_return_pending(&mut self, pending: bool) {
        if let Some(session) = &mut self.network { session.set_closing(pending); }
    }

    /// Snapshots occur only between fully applied canonical batches.
    pub(crate) fn save_boundary(&self) -> bool {
        #[cfg(vi_eos)]
        if let Some(session) = &self.network {
            return self.is_multiplayer_host()
                && session.save_boundary()
                && self.worker.as_ref().is_some_and(|worker| !worker.busy());
        }
        true
    }

    /// Finish already accepted work without receiving any new network input.
    /// If this fails, the previously published host checkpoint is kept.
    pub(crate) fn finish_multiplayer_round_for_save(&mut self) -> Result<()> {
        anyhow::ensure!(self.is_multiplayer_host(), "Only the host can finish a network checkpoint");
        #[cfg(vi_eos)]
        {
            let started = std::time::Instant::now();
            loop {
                self.poll_simulation()?;
                let worker = self.worker.as_mut().ok_or_else(|| anyhow::anyhow!("the simulation is not running"))?;
                let session = self.network.as_mut().ok_or_else(|| anyhow::anyhow!("network session stopped"))?;
                if session.finish_accepted_round(worker)? { return Ok(()); }
                anyhow::ensure!(started.elapsed() < std::time::Duration::from_secs(30),
                    "the last accepted network round did not finish in time");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        #[cfg(not(vi_eos))]
        anyhow::bail!("network checkpoints require EOS")
    }

    /// Chat is local presentation state, independent of the lockstep simulation.
    pub fn send_chat(&mut self, text: &str) -> Result<()> {
        #[cfg(vi_eos)]
        if let Some(session) = &mut self.network { return session.send_chat(text); }
        #[cfg(not(vi_eos))]
        let _ = text;
        anyhow::bail!("Чат доступен только в сетевой игре")
    }

    pub fn drain_chat(&mut self) -> Vec<(String, String)> {
        #[cfg(vi_eos)]
        if let Some(session) = &mut self.network { return session.drain_chat(); }
        Vec::new()
    }

    pub(crate) fn voice_session(&self) -> Option<u64> {
        #[cfg(vi_eos)]
        if let Some(session) = &self.network { return session.voice_session(); }
        None
    }

    pub(crate) fn send_voice(&self, frame: crate::voice::Frame, captured: std::time::Instant) {
        #[cfg(vi_eos)]
        if let Some(session) = &self.network { session.send_voice(frame, captured); }
        #[cfg(not(vi_eos))]
        let _ = (frame, captured);
    }

    pub(crate) fn drain_voice(&self) -> Vec<(u32, Vec3, crate::voice::Frame)> {
        #[cfg(vi_eos)]
        if let Some(session) = &self.network { return session.drain_voice(); }
        Vec::new()
    }

    pub fn end_multiplayer(&mut self) {
        #[cfg(vi_eos)]
        { self.network = None; }
        self.multiplayer_landing = None;
    }

    #[cfg(vi_eos)]
    pub fn start_multiplayer(&mut self, session: crate::lobby_transfer::GameSession, resume_host_checkpoint: bool) -> Result<()> {
        if session.local_actor == 0 && !resume_host_checkpoint { self.fork_multiplayer_save()?; }
        self.prepare_multiplayer_landings(session.local_actor as usize, session.names.len())?;
        self.paused = false;
        self.network = Some(session);
        Ok(())
    }

    /// All peers provision the same ordered permanent landing slots from the
    /// same image before the first lockstep hash. Reopening a checkpoint only fills missing slots.
    #[cfg(any(test, vi_eos))]
    pub(crate) fn prepare_multiplayer_landings(&mut self, local_actor: usize, count: usize) -> Result<()> {
        anyhow::ensure!((1..=4).contains(&count) && local_actor < count, "invalid arrival roster");
        anyhow::ensure!(self.worker.is_none(), "landing slots must be installed before simulation starts");
        let tutorial_enabled = self.multiplayer_tutorial_enabled.unwrap_or(true);
        self.multiplayer_tutorial_enabled = Some(tutorial_enabled);
        if self.machines.rocket_placement().is_none() {
            anyhow::ensure!(self.install_site(true), "could not install first landing site");
        }
        let existing: Vec<_> = self.machines.capsule_slots().collect();
        let legacy_rocket = existing.is_empty();
        let (base, base_rotation) = existing.first().map(|&(p, r, _)| (p, r))
            .or_else(|| self.machines.rocket_placement()).ok_or_else(|| anyhow::anyhow!("no landing site"))?;
        let center = self.world.center();
        for actor in existing.len()..count {
            let x = if actor & 1 == 0 { 0.0 } else { 1.0 };
            let z = if actor & 2 == 0 { 0.0 } else { 1.0 };
            let x = x + if legacy_rocket { 1.0 } else { 0.0 };
            let mut placed = false;
            for i in 0..8 {
                let spacing = (7.0 + i as f32 * 1.5) * VPM;
                let direction = (base - center + base_rotation * Vec3::new(x, 0.0, z) * spacing).normalize();
                let floor = center + direction * top_solid_radius(&self.world, direction);
                let rotation = basis_rotation(direction, base_rotation * Vec3::Z);
                if self.machines.place_crater_capsule_site(&mut self.world, floor, rotation).is_ok() { placed = true; break; }
            }
            anyhow::ensure!(placed, "no clear supported landing platform for actor {}", actor + 1);
        }
        let slot_count = self.machines.capsule_slots().count();
        for inactive in count..slot_count {
            self.machines.finish_actor_capsule_descent(inactive as u32);
        }
        self.refresh_shared_research_table();
        let slots: Vec<_> = self.machines.capsule_slots().collect();
        let (origin, rotation, arriving) = slots[local_actor];
        // The transferred tutorial step belongs to the host only. Guests with a
        // new/uncompleted arrival get their own lesson; landed slots don't restart.
        use crate::tutorial::Step;
        if !tutorial_enabled || (local_actor != 0 && !arriving) {
            self.tutorial.enter(Step::Complete);
        } else if local_actor != 0 || self.tutorial.step == Step::Descent {
            self.tutorial.enter(Step::FindResource);
        }
        if arriving || local_actor != 0 {
            let feet = if arriving {
                let pose = crate::tutorial::entry_pose(origin, rotation, local_actor, -(local_actor as f32));
                pose.origin + pose.rotation * Vec3::Y * (crate::tutorial::CAPSULE_FLOOR_M * VPM)
            } else {
                origin + rotation * Vec3::new(0.0, 0.05, 2.0) * VPM
            };
            self.player = Player::new(feet, rotation * Vec3::NEG_Z, self.player.config);
            self.refresh_player_colliders();
        }
        // Do not change the local toolbelt here: the worker must receive the
        // same host-owned tool state on every peer before guests reset controls.
        self.multiplayer_landing = Some(crate::tutorial::MultiplayerLanding {
            actor: local_actor, elapsed: 0.0, initial_arrivals: slots.iter().take(count).map(|&(_, _, arriving)| arriving).collect(),
        });
        Ok(())
    }

    pub(crate) fn arriving(&self) -> bool { self.local_arrival_elapsed().is_some() }

    fn local_arrival_elapsed(&self) -> Option<f32> {
        self.multiplayer_landing.as_ref()?.local_elapsed()
    }

    fn multiplayer_arrival_elapsed(&self, actor: usize, arriving: bool) -> Option<f32> {
        let arrival = self.multiplayer_landing.as_ref()?;
        if actor == arrival.actor { return arrival.local_elapsed(); }
        #[cfg(vi_eos)]
        if let Some(session) = &self.network {
            if !session.actor_active(actor as u32) { return None; }
            if let Some(visual) = session.render_actor_pose(actor as u32, Instant::now()) {
                return visual.arrival_s;
            }
        }
        (arriving && arrival.initial_arrivals.get(actor).copied().unwrap_or(false)).then(|| arrival.actor_elapsed(actor))
    }

    #[cfg(vi_eos)]
    fn remote_arrival_hidden(&self, actor: u32, visual_elapsed: Option<f32>) -> bool {
        visual_elapsed.is_some() || self.machines.capsule_slots().nth(actor as usize)
            .is_some_and(|(_, _, arriving)| self.multiplayer_arrival_elapsed(actor as usize, arriving).is_some())
    }

    fn multiplayer_entry_poses(&self) -> impl Iterator<Item = (usize, crate::tutorial::EntryPose)> + '_ {
        self.machines.capsule_slots().enumerate().filter_map(|(actor, (origin, rotation, arriving))| {
            let elapsed = self.multiplayer_arrival_elapsed(actor, arriving).or_else(|| {
                // The visually open door must not snap shut while the canonical
                // landing acknowledgment is still traversing the network.
                (arriving && self.multiplayer_landing.as_ref()?.initial_arrivals.get(actor).copied().unwrap_or(false))
                    .then_some(crate::tutorial::LANDING_END_S)
            });
            elapsed.map(|elapsed| (actor, crate::tutorial::entry_pose(origin, rotation, actor, elapsed)))
        })
    }

    fn multiplayer_arrival_camera(&self) -> Option<Camera> {
        let arrival = self.multiplayer_landing.as_ref()?;
        let elapsed = arrival.local_elapsed()?;
        let (origin, rotation, _) = self.machines.capsule_slots().nth(arrival.actor)?;
        let pose = crate::tutorial::entry_pose(origin, rotation, arrival.actor, elapsed);
        let up = rotation * Vec3::Y;
        let outward = rotation * Vec3::new(if arrival.actor & 1 == 0 { -1.0 } else { 1.0 }, 0.0,
            if arrival.actor & 2 == 0 { -1.0 } else { 1.0 }).normalize();
        let focus = pose.origin + up * (1.2 * VPM) - outward * (1.5 * VPM);
        let position = pose.origin + (outward * 12.0 + up * 7.0) * VPM;
        Some(Camera { position, forward: (focus - position).normalize(), up, fov_y: 75f32.to_radians() })
    }

    /// Cold shader preparation does not consume any of the player's cinematic.
    /// Network and world simulation still run while this presentation is hidden.
    pub(crate) fn set_arrival_visible(&mut self, visible: bool) { self.arrival_visible = visible; }

    fn update_multiplayer_arrival(&mut self, dt: f32) {
        let Some(arrival) = &mut self.multiplayer_landing else { return };
        let was_arriving = arrival.local_elapsed().is_some();
        if !self.paused && self.arrival_visible { arrival.elapsed = (arrival.elapsed + dt).min(crate::tutorial::LANDING_END_S + 3.0); }
        if was_arriving {
            if let Some((origin, rotation, _)) = self.machines.capsule_slots().nth(arrival.actor) {
                if let Some(elapsed) = arrival.local_elapsed() {
                    let pose = crate::tutorial::entry_pose(origin, rotation, arrival.actor, elapsed);
                    // The passenger has no contacts or controls; the actual position
                    // follows the capsule rather than standing on the destination pad.
                    self.player.feet = pose.origin + pose.rotation * Vec3::Y * (crate::tutorial::CAPSULE_FLOOR_M * VPM);
                    self.player.velocity = Vec3::ZERO;
                } else {
                    let feet = origin + rotation * Vec3::new(0.0, 0.05, 2.0) * VPM;
                    self.player.relocate(&self.world, feet, true);
                }
            }
        }
        if arrival.local_elapsed().is_none() && self.worker.is_none() {
            self.machines.finish_actor_capsule_descent(arrival.actor as u32);
        }
    }

    #[cfg(any(debug_assertions, test))]
    pub(crate) fn debug_players(&self) -> Vec<String> {
        #[cfg(vi_eos)]
        if let Some(session) = &self.network {
            return session.names.iter().enumerate().filter(|(index, _)| session.actor_active(*index as u32)).map(|(index, name)| {
                let actor = index as u32;
                let tags = match (actor == 0, actor == session.local_actor) {
                    (true, true) => " (хост, вы)",
                    (true, false) => " (хост)",
                    (false, true) => " (вы)",
                    _ => "",
                };
                let position = self.debug_player_pose(actor).ok().map_or_else(|| "позиция недоступна".into(),
                    |(feet, _)| format!("{feet:.2}"));
                format!("#{} {name}{tags} — {position}", index + 1)
            }).collect();
        }
        vec![format!("Вы (одиночная игра) — {:.2}", self.player.feet)]
    }

    #[cfg(any(debug_assertions, test))]
    pub(crate) fn debug_resolve_player(&self, query: &str) -> Result<u32, &'static str> {
        #[cfg(vi_eos)]
        if let Some(session) = &self.network { return session.resolve_debug_player(query); }
        #[cfg(not(vi_eos))]
        let _ = query;
        Err("Именованные игроки доступны только в сетевой игре")
    }

    #[cfg(any(debug_assertions, test))]
    pub(crate) fn debug_is_local_actor(&self, actor: u32) -> bool {
        #[cfg(vi_eos)]
        if let Some(session) = &self.network { return session.local_actor == actor; }
        let _ = actor;
        false
    }

    #[cfg(any(debug_assertions, test))]
    pub(crate) fn debug_player_pose(&self, actor: u32) -> Result<(Vec3, Vec3), &'static str> {
        #[cfg(vi_eos)]
        if let Some(session) = &self.network {
            if actor == session.local_actor { return Ok((self.player.feet, self.player.heading)); }
            return session.debug_authoritative_pose(actor, std::time::Instant::now())
                .map(|pose| (pose.feet, pose.heading)).ok_or("Нет свежей позиции игрока");
        }
        let _ = actor;
        Err("Игрок не найден")
    }

    /// The caller can address self on any debug build. Other players may be
    /// addressed only by the authenticated host and execute only a typed action.
    #[cfg(any(debug_assertions, test))]
    pub(crate) fn debug_player_control(&mut self, actor: Option<u32>, control: crate::debug_console::PlayerControl)
        -> Result<String, &'static str>
    {
        if actor.is_some_and(|actor| !self.debug_is_local_actor(actor)) {
            #[cfg(vi_eos)]
            if let Some(session) = &mut self.network {
                use crate::debug_console::PlayerControl;
                if let PlayerControl::Teleport(feet) | PlayerControl::TeleportNear { feet, .. } = control {
                    if !debug_point_in_world(feet, self.world.size_voxels() as f32) {
                        return Err("Координаты за пределами мира");
                    }
                }
                let actor = actor.unwrap();
                session.send_player_control(actor, control)?;
                let name = &session.names[actor as usize];
                return Ok(format!("Команда для {name} отправлена; выполняется автоматически в debug-сборке получателя"));
            }
            return Err("Игрок не найден");
        }
        self.apply_local_player_control(control)
    }

    #[cfg(any(debug_assertions, test))]
    fn apply_local_player_control(&mut self, control: crate::debug_console::PlayerControl) -> Result<String, &'static str> {
        use crate::debug_console::PlayerControl;
        if self.operator.is_some() || self.camera_override.is_some() || self.scenario_camera_active()
            || self.arriving() || self.tutorial.step == crate::tutorial::Step::Descent {
            return Err("Сначала выйдите из транспорта или завершите посадку/сценарий");
        }
        match control {
            PlayerControl::ToggleFly => {
                if self.player.noclip {
                    let feet = self.player.feet;
                    self.prepare_debug_destination(feet, 0.0)?;
                    if !self.debug_position_fits(feet, true) {
                        return Err("Нельзя отключить полёт внутри препятствия или за пределами мира");
                    }
                    let grounded = self.player.can_stand_at(&self.world, feet);
                    self.player.noclip = false;
                    self.player.relocate(&self.world, feet, grounded);
                } else {
                    self.player.noclip = true;
                    let feet = self.player.feet;
                    self.player.relocate(&self.world, feet, false);
                }
                self.reset_debug_motion();
                Ok(if self.player.noclip { "Полёт включён" } else { "Полёт выключен" }.into())
            }
            PlayerControl::Teleport(feet) => self.debug_teleport_to(feet, None),
            PlayerControl::TeleportNear { feet, heading } => self.debug_teleport_to(feet, Some(heading)),
        }
    }

    #[cfg(any(debug_assertions, test))]
    fn prepare_debug_destination(&mut self, feet: Vec3, extra_m: f32) -> Result<(), &'static str> {
        let size = self.world.size_voxels() as f32;
        if !debug_point_in_world(feet, size) { return Err("Координаты за пределами мира"); }
        let pad = Vec3::splat((self.player.config.height + self.player.config.radius + extra_m + 0.5) * VPM);
        self.world.prepare_region((feet - pad).max(Vec3::ZERO), (feet + pad).min(Vec3::splat(size)));
        self.refresh_player_colliders_at(feet);
        Ok(())
    }

    #[cfg(any(debug_assertions, test))]
    fn debug_position_fits(&self, feet: Vec3, flying: bool) -> bool {
        let up = self.world.up_at(feet);
        if !debug_body_in_world(feet, up, self.player.config.height * VPM, self.player.config.radius * VPM,
            self.world.size_voxels() as f32) { return false; }
        if flying { self.player.can_fit_at(&self.world, feet) }
        else { self.player.can_stand_at(&self.world, feet) }
    }

    #[cfg(any(debug_assertions, test))]
    fn debug_teleport_to(&mut self, origin: Vec3, near_heading: Option<Vec3>) -> Result<String, &'static str> {
        self.prepare_debug_destination(origin, if near_heading.is_some() { 5.0 } else { 0.0 })?;
        let candidates = if let Some(heading) = near_heading {
            debug_near_candidates(origin, heading, self.world.up_at(origin), VPM)
        } else { vec![origin] };
        // Prefer supported placements beside another player, but an explicit
        // free-air coordinate is valid too: ordinary gravity resumes from rest.
        let supported = (!self.player.noclip).then(|| candidates.iter().copied()
            .find(|&feet| self.debug_position_fits(feet, false))).flatten();
        let free = supported.or_else(|| candidates.into_iter().find(|&feet| self.debug_position_fits(feet, true)));
        let Some(feet) = free else {
            // Destination probing changed only collision caches; restore the
            // local player's actual neighbourhood on failure.
            self.refresh_player_colliders();
            return Err("Нет свободного места для перемещения; выберите другое место");
        };
        let grounded = !self.player.noclip && supported.is_some();
        self.player.relocate(&self.world, feet, grounded);
        self.refresh_player_colliders();
        self.reset_debug_motion();
        Ok(format!("Перемещение в мировых вокселях: {feet:.2}"))
    }

    #[cfg(any(debug_assertions, test))]
    fn reset_debug_motion(&mut self) {
        self.physics_acc = 0.0;
        self.primary_latched = false;
        self.secondary_latched = false;
        self.remove_latched = None;
        self.carry_pending = false;
        self.cancel_remove();
        self.arm_work = 0.0;
        self.viewmodel_work = 0.0;
        self.hand_swing = Default::default();
        *self.scene.rig_mut() = crate::body_rig::BodyRig::new(self.player.heading);
        self.refresh_target();
        // The next render and simulation frame take their focus from the
        // new player position. No authoritative simulation timer is reset.
    }

    #[cfg(all(any(debug_assertions, test), vi_eos))]
    fn poll_debug_player_controls(&mut self) {
        let controls = self.network.as_mut().map_or_else(Vec::new, |session| session.drain_player_controls());
        for control in controls {
            let result = match self.apply_local_player_control(control) {
                Ok(message) => message,
                Err(error) => format!("Команда хоста отклонена: {error}"),
            };
            self.tools.debug_results.push(result);
        }
    }

    #[cfg(any(debug_assertions, test))]
    pub fn toggle_debug_puppet(&mut self) -> Result<bool, &'static str> {
        #[cfg(vi_eos)]
        {
            if self.network.is_none() { return Err("Манекен доступен только в сетевой игре"); }
            let up = self.player.up(&self.world);
            let forward = (self.player.heading - up * self.player.heading.dot(up)).normalize_or(up.any_orthonormal_vector());
            let right = forward.cross(up).normalize_or_zero();
            // Constant visual offset so a first-person observer can see the puppet;
            // it does not follow the camera rotation and has no collision.
            let offset = (forward * 3.0 + right * 1.25) * VPM;
            return Ok(self.network.as_mut().unwrap().toggle_puppet(offset));
        }
        #[cfg(not(vi_eos))]
        { Err("Манекен доступен только в сетевой игре") }
    }

    #[cfg(vi_eos)]
    pub fn draw_network_names(&self, ui: &egui::Ui, camera: &Camera) {
        let Some(session) = &self.network else { return };
        let rect = ui.ctx().content_rect();
        let right = camera.forward.cross(camera.up).normalize_or_zero();
        let up = right.cross(camera.forward).normalize_or_zero();
        let scale = rect.height() / (2.0 * (camera.fov_y * 0.5).tan());
        for (actor, name, state) in session.render_peers(std::time::Instant::now()) {
            if self.remote_arrival_hidden(actor, state.arrival_s) { continue; }
            let point = state.feet + self.world.up_at(state.feet) * (2.1 * VPM);
            let d = point - camera.position;
            let depth = d.dot(camera.forward);
            if depth <= 1.0 || d.length() > 80.0 * VPM { continue; }
            let screen = rect.center() + egui::vec2(d.dot(right), -d.dot(up)) * (scale / depth);
            if !rect.contains(screen) { continue; }
            let painter = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("network_names")));
            painter.text(screen + egui::vec2(1.0, 1.0), egui::Align2::CENTER_BOTTOM, &name, egui::FontId::proportional(16.0), egui::Color32::BLACK);
            painter.text(screen, egui::Align2::CENTER_BOTTOM, &name, egui::FontId::proportional(16.0), egui::Color32::WHITE);
        }
    }

    /// Scene models, with first-person tools assigned to the foreground pass.
    pub fn model_instances(&self) -> Vec<vi_render::ModelInstance> {
        #[cfg(any(debug_assertions, test))]
        if let Some(scene) = &self.cataclysm { return scene.models(); }
        let mut models = self.authored_model_instances();
        // Always present so the body's shadow exists in first person, where it is not drawn.
        let intro_player = self.intro_player();
        let player = intro_player.as_ref().unwrap_or(&self.player);
        let body_visible = self.player_body_visible(player);
        let pose = if intro_player.is_some() {
            crate::body_rig::BodyRig::standing(player.heading, player.pitch, player.up(&self.world))
        } else {
            self.scene.avatar().rig.pose()
        };
        let mut body = self.scene.avatar().model.body_instance(player, &self.world, &pose, !body_visible);
        if let Some(height) = self.tutorial.descent_height().filter(|_| intro_player.is_none() && self.camera_override.is_none()) {
            // Legacy saves can still be in the intro with a separate cargo rocket on the pad.
            let up = self.player.up(&self.world);
            let lift = up * height;
            body.transform.w_axis += lift.extend(0.0);
            models.push(self.machine_models.capsule.instance(
                self.player.feet + lift - up * (0.10 * VPM), basis_rotation(up, self.player.heading), self.tutorial.capsule_openness(),
            ));
        }
        if self.local_arrival_elapsed().is_none() { models.push(body.clone()); }
        #[cfg(vi_eos)]
        if let Some(session) = &self.network {
            for (actor, _, state) in session.render_peers(std::time::Instant::now()) {
                if self.remote_arrival_hidden(actor, state.arrival_s) { continue; }
                // Cosmetic input is never allowed to create models at invalid/extreme positions.
                let radial = state.feet - self.world.center();
                if !state.feet.is_finite() || radial.length_squared() < 1e-4
                    || radial.length_squared() > (self.world.boundary_radius() * 2.0).powi(2) { continue; }
                let mut remote = Player::new(state.feet, state.heading.normalize(), self.player.config);
                remote.pitch = state.pitch;
                remote.grounded = state.grounded;
                remote.velocity = state.velocity;
                let pose = state.body.unwrap_or_else(|| crate::body_rig::BodyRig::standing(remote.heading, remote.pitch, remote.up(&self.world)));
                let avatar = &self.scene.avatar().model;
                let up = state.body_up.map(|up| up.normalize()).unwrap_or_else(|| remote.body_up(&self.world));
                let mut body = avatar.body_instance_with_up(&remote, &self.world, &pose, up, false);
                body.layer = vi_render::ModelLayer::World;
                if let Some(held) = state.held {
                    if PlayerModel::has_hand_model(held.tool) {
                        if let Some(mut instance) = avatar.tool_instance(&body,&pose,held.tool,false) {
                            instance.layer = vi_render::ModelLayer::World;
                            if held.tool == Tool::Shovel {
                                let heap = held.payload.and_then(|(material,fill)| avatar.shovel_heap(&instance,material,fill));
                                models.extend(self.box_models.instances(heap));
                            }
                            models.extend(self.combo_attachment_models(&instance, held.tool));
                            models.push(instance);
                        }
                    } else {
                        let mut boxes = Vec::new();
                        self.tool_palette.append_held(&mut boxes,avatar.body_hand_basis(&body),held);
                        models.extend(self.box_models.instances(boxes));
                    }
                }
                models.push(body);
            }
        }
        models.extend(self.drone_model());
        models.extend(self.box_models.instances(self.object_instances_with_held(false).into_iter().filter(|o| !o.uses_object_pass())));
        if self.operator.is_some() || self.camera_override.is_some() || self.local_arrival_elapsed().is_some() {
            return models;
        }
        let held = self.held_tool(self.tools.swing_phase(0.0));
        let tool = held.tool;
        let view_tool = (!body_visible).then(|| self.viewmodel_pose(held));
        let world_tool_visible = (intro_player.is_some() || !self.tools_hidden_in_air())
            && view_tool.is_none_or(|view| view.layer == vi_render::ModelLayer::Viewmodel);
        // The actual avatar and held item remain on the existing world-space
        // rig in third person and for shadows. They never supply the visible
        // first-person tool's transform.
        if world_tool_visible {
            if PlayerModel::has_hand_model(tool) {
                if let Some(model) = self.scene.avatar().model.tool_instance(&body, &pose, tool, !body_visible) {
                    models.extend(self.shovel_load_boxes(Some(&model), tool).into_iter().map(|mut m| {
                        m.layer = model.layer; m.shadow_only = model.shadow_only; m
                    }));
                    models.extend(self.combo_attachment_models(&model, tool));
                    models.push(model);
                }
            } else {
                let mut boxes = Vec::new();
                self.append_held_tool(&mut boxes, Some(&body));
                models.extend(self.box_models.instances(boxes).into_iter().map(|mut m| {
                    m.layer = vi_render::ModelLayer::Player;
                    m.shadow_only = !body_visible;
                    m
                }));
            }
        }
        if let Some(view) = view_tool {
            // Idle tools use foreground depth; active contact tools use world
            // projection and depth. Do not draw the original hand copy too.
            self.append_camera_tool_models(&mut models, view);
        }
        models
    }

    fn append_camera_tool_models(&self, models: &mut Vec<vi_render::ModelInstance>, view: crate::player_model::ViewmodelPose) {
        let tool = view.held.tool;
        if PlayerModel::has_hand_model(tool) {
            if let Some(model) = self.scene.avatar().model.viewmodel_instance(view) {
                let heap = (tool == Tool::Shovel).then_some(view.held.payload).flatten()
                    .and_then(|(material, fill)| self.scene.avatar().model.shovel_heap(&model, material, fill));
                models.extend(self.box_models.instances(heap).into_iter().map(|mut m| {
                    m.layer = view.layer; m
                }));
                models.extend(self.combo_attachment_models(&model, tool));
                models.push(model);
            }
        } else {
            let mut boxes = Vec::new();
            self.tool_palette.append_held(&mut boxes, view.basis, view.held);
            models.extend(self.box_models.instances(boxes).into_iter().map(|mut m| {
                m.layer = view.layer; m
            }));
        }
    }

    /// The drone's glTF model, upright at its position and facing the player's heading.
    fn drone_model(&self) -> Option<vi_render::ModelInstance> {
        let position = self.tools.drone.position.filter(|_| self.world_campaign().research.drone > 0)?;
        let position = self.presentation.drone_position(position,self.tick_alpha());
        let up = self.world.up_at(position);
        let heading = self.player.heading;
        let rotation = if heading.cross(up).length_squared() > 1e-6 { basis_rotation(up, heading) } else { glam::Quat::IDENTITY };
        let (motion, time) = self.tools.drone.animation(self.time);
        self.machine_models.drone_instance(position, rotation, motion, time)
    }

    fn tools_hidden_in_air(&self) -> bool {
        self.scene.avatar().rig.airborne()
    }

    /// The final tool reuses the animated drill with a visibly distinct hollow
    /// suction collar; the attachment follows the very same hand transform.
    fn combo_attachment_models(&self, instance: &vi_render::ModelInstance, tool: Tool) -> Vec<vi_render::ModelInstance> {
        if tool != Tool::DrillVacuum { return Vec::new(); }
        let mut boxes = Vec::new();
        self.tool_palette.append_combo_nozzle(&mut boxes, instance.transform);
        self.box_models.instances(boxes).into_iter().map(|mut m| {
            m.layer = instance.layer;
            m.shadow_only = instance.shadow_only;
            m
        }).collect()
    }

    /// The portion lying on the shovel's blade, in the colour of its material.
    fn shovel_load_boxes(&self, shovel: Option<&vi_render::ModelInstance>, tool: Tool) -> Vec<vi_render::ModelInstance> {
        let heap = (tool == Tool::Shovel).then_some(()).and(shovel).zip(self.tools.shovel_payload());
        let boxes = heap.and_then(|(shovel, (material, fill))| self.scene.avatar().model.shovel_heap(shovel, u32::from(material), fill));
        self.box_models.instances(boxes)
    }

    /// Models that come from glTF assets and procedural meshes, without the box bridge.
    fn authored_model_instances(&self) -> Vec<vi_render::ModelInstance> {
        let mut models = self.scene.imported_models(self.time);
        let entry_poses: Vec<_> = self.multiplayer_entry_poses().collect();
        let mut capsule_actor = 0usize;
        let placements = self.machines.model_placements(self.tick_alpha()).filter_map(|mut pose| {
            if pose.placement.kind == vi_machines::MachineKind::CargoCapsule {
                let actor = capsule_actor;
                capsule_actor += 1;
                if entry_poses.iter().any(|&(index, _)| index == actor) { return None; }
            }
            if let (Some(vi_machines::SiteModelPose::Capsule { .. }), Some(height)) = (pose.site, self.tutorial.descent_height()) {
                pose.site = Some(vi_machines::SiteModelPose::Capsule {
                    altitude_m: Some(height / VPM),
                    openness: self.tutorial.capsule_openness(),
                });
            }
            Some(pose)
        });
        models.extend(self.machine_models.instances(placements, self.time));
        for (_, pose) in entry_poses {
            models.push(self.machine_models.capsule.instance(pose.origin, pose.rotation, pose.openness));
        }
        if matches!(self.tools.tool, Tool::Build(_)) && self.remove_zone.is_none() {
            if let Some(plan) = self.build_plan() {
                let invalid = plan.in_air || self.build_verdict(&plan.line) == BuildVerdict::Forbidden;
                for placement in self.machines.line_placements(&plan.line) {
                    if let Some(mut model) = self.machine_models.preview(placement) {
                        if invalid { model.build = Some(vi_render::BuildFx::invalid_preview()); }
                        models.push(model);
                    }
                }
            }
        }
        for section in self.machines.rails().sections() {
            models.extend(self.rail_models.path_instances(&section.path));
        }
        let support_model = |support: &vi_machines::rail::RailSupport| {
            let up = support.anchor.up.normalize_or(Vec3::Y);
            let right = up.cross(support.anchor.outward).normalize_or(up.any_orthonormal_vector());
            let forward = right.cross(up);
            let rotation = glam::Quat::from_mat3(&glam::Mat3::from_cols(right, up, forward));
            let height = support.anchor.position.distance(support.ground) * vi_core::units::WORLD_VOXEL_SIZE_M;
            self.rail_models.support_instances(vi_machines::rail_geometry::RailPose { position: support.anchor.position, rotation }, height)
        };
        models.extend(self.machines.rails().supports().iter().flat_map(&support_model));
        for port in self.machines.rail_ports().into_iter().filter(|p| p.depot) { models.push(self.rail_models.depot_instance(port.anchor)); }
        for cart in self.machines.rails().carts() {
            if matches!(cart.phase, vi_machines::rail::RailCartPhase::Parked { .. }) { continue; }
            if let Some(pose) = self.presentation.cart_pose(&self.machines,cart,self.tick_alpha()) {
                models.push(self.rail_models.cart_instance(pose));
            }
        }
        let rail_preview = if matches!(self.tools.tool, Tool::Rail(_)) {
            crate::rail_build::preview_blocked(&self.tools, &self.world, &self.machines, self.target.as_ref(), self.player.eye(&self.world), self.player.view_dir(&self.world))
        } else { Err(crate::rail_build::RailBlocked { error: vi_machines::rail::RailBuildError::InvalidEndpoint, failure: None }) };
        if let Err(blocked) = &rail_preview {
            models.extend(crate::rail_ghost::path_instances(blocked, &self.rail_models));
        }
        if let Ok(plan) = rail_preview {
            use vi_machines::rail::{RailBuild, RailCart, RailCartPhase};
            if !matches!(plan.command, RailBuild::Turnaround { .. }) {
                if let Some(path) = &plan.path { models.extend(self.rail_models.path_instances(path)); }
            }
            models.extend(plan.auto_supports.iter().flat_map(&support_model));
            if let RailBuild::Cart { section, distance_m, lane } = plan.command {
                let preview_cart = RailCart {
                    id: 0, section, distance_m, lane,
                    cargo: Default::default(), phase: RailCartPhase::Travelling,
                };
                if let Some(pose) = self.machines.rail_cart_pose(&preview_cart) {
                    models.push(self.rail_models.cart_instance(pose));
                }
            }
        }
        models
    }

    /// Cinematic lighting affects this scene, without changing saved graphics preferences.
    #[cfg(any(debug_assertions, test))]
    pub fn configure_scenario_renderer(&self, renderer: &mut vi_render::VoxelRenderer) {
        renderer.set_world_visible(self.cataclysm.as_ref().is_none_or(|scene| scene.intact()));
        if self.cataclysm.is_some() {
            renderer.model_pbr.ambient = 0.18;
            renderer.model_shadows = false;
            // After impact the original terrain must not shadow the moving fragments.
            if !self.cataclysm.as_ref().unwrap().intact() {
                renderer.shadows = vi_render::ShadowMode::Off;
            }
            renderer.fog_density = 0.0;
        }
    }

    fn scenario_camera_active(&self) -> bool {
        #[cfg(any(debug_assertions, test))]
        { self.cataclysm.is_some() }
        #[cfg(not(any(debug_assertions, test)))]
        { false }
    }

    /// Registers a primary click so it reaches the next simulation tick even if none runs
    /// this frame.
    pub fn press_primary(&mut self) {
        if self.operator.is_some() { return; }
        self.primary_latched = true;
    }

    pub fn press_secondary(&mut self) {
        if self.operator.is_some() { return; }
        self.secondary_latched = true;
    }

    /// Start removing the building under the crosshair.
    pub fn press_remove(&mut self) {
        if let Some(target) = self.aimed_rail_object() {
            self.rail_remove_zone = Some((target, 0.0));
            return;
        }
        self.remove_zone = self.structure_hit()
            .filter(|hit| self.machines.target_is_removable(hit.cell))
            .and_then(|hit| self.machines.target_machine(hit.cell))
            .map(|(id, bounds)| (id, bounds, 0.0));
    }

    pub fn release_remove(&mut self) { self.remove_zone = None; self.rail_remove_zone = None; }
    pub fn cancel_remove(&mut self) { self.remove_zone = None; self.rail_remove_zone = None; }

    fn aimed_rail_object(&self) -> Option<crate::rail_build::RailRemoval> {
        let camera = self.camera();
        crate::rail_build::removal_hit(&self.world, &self.machines, self.structure_hit().as_ref(), camera.position, camera.forward)
    }

    pub fn removal_progress(&self) -> Option<f32> {
        self.remove_zone.map(|(_, _, elapsed)| (elapsed / 1.0).clamp(0.0, 1.0)).or_else(|| self.rail_remove_zone.map(|(_, elapsed)| elapsed.clamp(0.0, 1.0)))
    }

    /// Advances physics and simulation by a frame of `dt` seconds.
    pub fn update(&mut self, dt: f32, input: &FrameInput) -> Result<()> {
        #[cfg(any(debug_assertions, test))]
        if let Some(scene) = &mut self.cataclysm {
            let dt = dt.clamp(0.0, 0.1);
            scene.update(dt, input, self.paused);
            self.time = scene.elapsed;
            self.tick_count = (self.time * SIM_HZ) as u64;
            return Ok(());
        }
        self.presentation.clock.advance(dt);
        self.poll_simulation()?;
        #[cfg(all(any(debug_assertions, test), vi_eos))]
        self.poll_debug_player_controls();
        self.player.jetpack = self.jetpack();
        let dt = dt.min(0.1);
        let locked_input = FrameInput::default();
        self.update_multiplayer_arrival(dt);
        let arriving = self.local_arrival_elapsed().is_some();
        if arriving {
            self.primary_latched = false; self.secondary_latched = false; self.carry_pending = false;
            self.remove_latched = None; self.inventory_actions_pending.clear();
        }
        let input = if self.tutorial.step == crate::tutorial::Step::Descent || arriving { &locked_input } else { input };
        let mut rig_action = self.rig_input(input);
        let input = if self.operator.is_some() { &locked_input } else { input };
        if let Some((id, bounds, elapsed)) = self.remove_zone {
            let aimed = self.structure_hit().and_then(|hit| self.machines.target_machine(hit.cell)).map(|(id, _)| id);
            if aimed != Some(id) {
                self.remove_zone = None;
            } else if elapsed + dt >= 1.0 {
                self.remove_latched = Some(id);
                self.remove_zone = None;
            } else {
                self.remove_zone = Some((id, bounds, elapsed + dt));
            }
        }

        if let Some((target, elapsed)) = self.rail_remove_zone {
            if self.aimed_rail_object() != Some(target) { self.rail_remove_zone = None; }
            else if elapsed + dt >= 1.0 {
                self.inventory_actions_pending.push(match target {
                    crate::rail_build::RailRemoval::Cart(id) => crate::tools::InventoryAction::RemoveRailCart { id },
                    crate::rail_build::RailRemoval::Object(id) => crate::tools::InventoryAction::RemoveRail { id },
                    crate::rail_build::RailRemoval::Turnaround(endpoint) => crate::tools::InventoryAction::RemoveTurnaround { endpoint },
                });
                self.rail_remove_zone = None;
            } else { self.rail_remove_zone = Some((target, elapsed + dt)); }
        }

        if !self.player.noclip {
            let pad = Vec3::splat(vi_core::units::VOXELS_PER_METRE * 0.7);
            let top = self.player.feet
                + self.player.up(&self.world) * (self.player.config.height * vi_core::units::VOXELS_PER_METRE);
            let sweep = self.player.velocity * dt;
            self.world.prepare_region(
                self.player.feet.min(top).min(self.player.feet + sweep) - pad,
                self.player.feet.max(top).max(top + sweep) + pad,
            );
        }
        let active = self.active_sim_chunks().to_vec();
        self.world.protect_simulation(&active);
        self.time += dt;
        let working = if (input.primary && self.tools.intake_available()) || input.secondary { 1.0 } else { 0.0 };
        self.arm_work += (working - self.arm_work) * (1.0 - (-10.0 * dt).exp());
        let target_work = if input.primary && self.tools.intake_available() { 1.0 } else { 0.0 };
        self.viewmodel_work += (target_work - self.viewmodel_work) * (1.0 - (-18.0 * dt).exp());
        // Do not use sim_acc for the hand: the async worker resets it before publishing a pose.
        let target = self.tools.swing_phase(0.0)
            .map(|phase| tool_model::swing_pose(self.tools.tool, phase)).unwrap_or_default();
        self.hand_swing = self.hand_swing.approach(target, dt);

        #[cfg(any(debug_assertions, test))]
        let physics_started = self.profile_physics.then(std::time::Instant::now);
        self.refresh_player_colliders();
        let physics_dt = 1.0 / PHYSICS_HZ;
        self.physics_acc += dt;
        let mut movement = input.movement;
        movement.using_tool = (input.primary || input.secondary)
            && matches!(self.tools.tool, Tool::Shovel | Tool::Pickaxe | Tool::Vacuum | Tool::HandDrill | Tool::DrillVacuum | Tool::Dynamite | Tool::LightCube);
        // A new key cannot move through the preceding stall. Split at its press time;
        // keys held earlier keep moving, while released keys never enter a catch-up queue.
        let timing = input.movement_timing.unwrap_or_default();
        let mut steps = 0;
        if self.operator.is_some() || arriving {
            self.physics_acc = 0.0;
            self.player.velocity = Vec3::ZERO;
        }
        while self.physics_acc >= physics_dt && steps < MAX_PHYSICS_STEPS_PER_FRAME {
            let end = self.physics_acc - physics_dt;
            let mut start = self.physics_acc;
            while start > end {
                let next = timing.changes().into_iter()
                    .filter(|&age| age > end && age < start)
                    .max_by(f32::total_cmp).unwrap_or(end);
                let current = timing.at(movement, (start + next) * 0.5);
                self.player.update(&self.world, &current, start - next);
                movement.look = Vec2::ZERO;
                start = next;
            }
            self.physics_acc = end;
            steps += 1;
        }
        // Likewise the 0.1 s frame clamp bounds the steps due per frame; no step is discarded.
        if !arriving && movement.look != Vec2::ZERO {
            // No physics step this frame: still turn the camera.
            self.player.update(
                &self.world,
                &PlayerInput {
                    look: movement.look,
                    ..Default::default()
                },
                0.0,
            );
        }

        #[cfg(any(debug_assertions, test))]
        if let Some(started) = physics_started {
            self.physics_ms = started.elapsed().as_secs_f32() * 1000.0;
        }
        if !arriving { self.update_space_death(); }

        self.refresh_target();
        let sprinting = movement.sprint && !movement.using_tool && (movement.forward != 0.0 || movement.right != 0.0);
        self.update_body_rig(dt, sprinting);
        self.update_tutorial(dt);
        #[cfg(vi_eos)]
        if self.network.is_some() {
            let mut held = self.held_tool(self.tools.swing_phase(0.0));
            if !matches!(held.tool, Tool::Pickaxe | Tool::Shovel) { held.visual_swing = Some(self.hand_swing); }
            held.fill = held.fill.clamp(0.0,1.0);
            held.payload = held.payload.map(|(material,fill)| (material,fill.clamp(0.0,1.0)));
            let visible = !arriving && self.operator.is_none() && self.camera_override.is_none() && !self.tools_hidden_in_air();
            let visual = crate::peer_pose::VisualPose {
                feet: self.player.feet, heading: self.player.heading, velocity: self.player.velocity,
                pitch: self.player.pitch, grounded: self.player.grounded, arrival_s: self.local_arrival_elapsed(),
                body_up: Some(self.player.body_up(&self.world)),
                body: Some(self.scene.avatar().rig.pose()), held: visible.then_some(held),
            };
            let now = std::time::Instant::now();
            let session = self.network.as_mut().unwrap();
            session.publish_visual(visual,now);
            session.poll_visual(now);
        }

        let sim_dt = 1.0 / SIM_HZ;
        self.sim_acc += dt;
        let anchor = self.tool_anchor();
        let (aim_eye, aim_look) = self.aim_eye_look();
        if let Some(worker) = &mut self.worker {
            #[cfg(vi_eos)]
            if let Some(session)=&mut self.network {session.poll_transport(worker)?;}
            let round_dt=sim_dt;
            #[cfg(vi_eos)] let networked=self.network.is_some();
            #[cfg(not(vi_eos))] let networked=false;
            let mut scheduled=0;
            while self.sim_acc>=round_dt && scheduled<MAX_SIM_TICKS_PER_FRAME {
                #[cfg(vi_eos)] let ready=self.network.as_ref().map_or(!worker.busy(),|session|session.can_submit()&&worker.prediction_queue_available());
                #[cfg(not(vi_eos))] let ready=!worker.busy();
                if !ready {break;}
                scheduled+=1;
                let player_capsule=self.player.collider(&self.world);
                if !self.paused {self.inventory_actions_pending.extend(rig_action.take());}
                let request = TickRequest {
                    controls: self.tools.clone(),
                    input: ToolInput {
                        remove: self.remove_latched,
                        primary: input.primary,
                        secondary: input.secondary,
                        primary_pressed: self.primary_latched,
                        secondary_pressed: self.secondary_latched,
                        carry: std::mem::take(&mut self.carry_pending),
                        anchor,
                        // Reconstructed from the single authoritative TickRequest capsule.
                        player_capsule: None,
                    },
                    target: self.target,
                    eye: aim_eye,
                    look: aim_look,
                    focus: self.player.feet,
                    player_capsule,
                    player_noclip: self.player.noclip || arriving,
                    player_mass_kg: self.player.config.mass_kg,
                    foot_pressure: if self.paused || arriving {
                        FootPressure::default()
                    } else {
                        self.player.pending_foot_pressure()
                    },
                    paused: self.paused,
                    capsule_landed: !arriving && self.tutorial.capsule_has_landed(),
                    world_rules: self.world_rules_pending.take(),
                    ship_fraction: self.debug_ship_pending.take(),
                    send_rocket: std::mem::take(&mut self.debug_send_rocket),
                    grant_progression: std::mem::take(&mut self.debug_grant_progression_pending),
                    reward_toggles: std::mem::take(&mut self.reward_toggles_pending),
                    reward_pickups: std::mem::take(&mut self.reward_pickups_pending),
                    inventory_actions: std::mem::take(&mut self.inventory_actions_pending),
                    network_observations: None, budget: self.sim_budget,
                };
                #[cfg(any(debug_assertions, test))]
                if let Some(recorder) = &mut self.recorder { recorder.on_tick(&request); }
                let gpu_grains=self.graphics.gpu_grain_simulation;
                #[cfg(any(debug_assertions,test))]
                let gpu_grains=gpu_grains && self.recorder.is_none();
                #[cfg(vi_eos)]
                if let Some(session) = &mut self.network {
                    let observations = request.observed_targets(&self.machines);
                    session.submit(worker, &request, crate::lobby_transfer::PeerPose::from_player(&self.player), observations)?;
                } else { worker.submit_interactive(request,gpu_grains)?; }
                #[cfg(not(vi_eos))]
                worker.submit_interactive(request,gpu_grains)?;
                #[cfg(any(debug_assertions, test))]
                if let Some(recorder) = &mut self.recorder { recorder.after_submit(worker); }
                if !self.paused {
                    self.player.take_foot_pressure();
                }
                self.primary_latched = false;
                self.secondary_latched = false;
                self.remove_latched = None;
                self.sim_acc -= round_dt;
            }
            #[cfg(vi_eos)]
            if let Some(session)=&mut self.network {session.service_ready(worker)?;}
            // Keep bounded pending input and preserve unsampled action latches.
            // Never create a large catch-up queue after a stall.
            self.sim_acc=self.sim_acc.min(if networked {round_dt*MAX_SIM_TICKS_PER_FRAME as f32}else{round_dt});
            return Ok(());
        }
        let mut ticks = 0;
        while self.sim_acc >= sim_dt && ticks < MAX_SIM_TICKS_PER_FRAME {
            let tool_input = ToolInput {
                remove: self.remove_latched,
                primary: input.primary,
                secondary: input.secondary,
                primary_pressed: self.primary_latched,
                secondary_pressed: self.secondary_latched,
                carry: std::mem::take(&mut self.carry_pending),
                anchor: self.tool_anchor(),
                player_capsule: (!self.player.noclip)
                    .then(|| self.player.collider(&self.world)),
            };
            self.primary_latched = false;
            self.secondary_latched = false;
            self.remove_latched = None;
            if !self.paused { self.inventory_actions_pending.extend(rig_action); }
            self.tick(tool_input);
            self.sim_acc -= sim_dt;
            ticks += 1;
        }
        // No tick is dropped when behind: the frame step is clamped to 0.1 s above, so at most
        // three ticks come due per frame and the backlog cannot grow. Game time slows instead.
        Ok(())
    }

    pub fn start_background_simulation(&mut self) -> Result<()> {
        #[cfg(any(debug_assertions, test))]
        if self.cataclysm.is_some() { return Ok(()); }
        if self.worker.is_none() {
            self.presentation.seed(&self.machines,self.tools.drone.position);
            self.background_active = self.sim.active_chunks().to_vec();
            let stats = self.sim.stats;
            let world = self.world.simulation_snapshot();
            let sim = std::mem::replace(&mut self.sim, GranularSim::new(&self.world));
            self.sim.stats = stats;
            self.worker = Some(SimWorker::new(
                world,
                sim,
                self.machines.clone(),
                self.tools.clone(),
                self.meteors.clone(),
                self.generator_revision,
            )?);
            self.world.drain_wake_bricks();
            #[cfg(vi_eos)]
            if self.network.as_ref().is_some_and(|session| session.local_actor != 0) {
                self.tools = Toolbelt::new();
                let progression = self.machines.progression().clone();
                self.tools.sync_campaign(self.machines.campaign().clone(), progression.tool_strength,
                    progression.backpack_capacity_voxels, progression.shovel_capacity_voxels, progression.dynamite_energy);
            }
        }
        Ok(())
    }

    fn poll_simulation(&mut self) -> Result<()> {
        // Apply the shared-world result or a disposable local prediction.
        // Only confirmed results contribute to the global TPS.
        for _ in 0..6 {
            let Some(result) = self
            .worker
            .as_mut()
            .map(SimWorker::poll)
            .transpose()?
            .flatten()
            else { break };
            #[cfg(any(debug_assertions, test))]
            if let Some(recorder) = &mut self.recorder { recorder.on_result(&result); }
            if result.confirmed {
                self.config.rules = result.confirmed_world_rules;
                if self.world_rules_target == Some(self.config.rules) { self.world_rules_target = None; }
            }
            if result.preserve_prediction {
                // The worker has confirmed the head, not replaced the visible
                // speculative suffix. Never overwrite local prediction with a
                // canonical snapshot from several ticks earlier.
                #[cfg(vi_eos)]
                if let Some(local) = self.network.as_ref().and_then(|session|
                    result.network_actors.iter().find(|view| view.actor == session.local_actor)) {
                    self.player.apply_impulse_m_s(local.player_impulse_m_s);
                    #[cfg(any(debug_assertions, test))]
                    let mut debug_results = std::mem::take(&mut self.tools.debug_results);
                    self.tools.copy_confirmed_effects_from(&local.tools);
                    #[cfg(any(debug_assertions, test))]
                    { debug_results.append(&mut self.tools.debug_results); self.tools.debug_results = debug_results; }
                }
                self.meteors = result.meteors;
                self.log_sim_timings(result.timings);
                self.background_tick_ms = result.tick_ms;
                if result.confirmed { self.background_ticks += 1; }
                continue;
            }
            let displayed_alpha = self.tick_alpha();
            self.presentation.seed(&self.machines,self.tools.drone.position);
            let apply_started = Instant::now();
            self.world.apply_simulation_updates(result.updates);
            self.world_apply_ms += apply_started.elapsed().as_secs_f32() * 1000.0;
            self.log_sim_timings(result.timings);
            self.world.set_flights(result.flights);
            self.world.set_fragments(result.fragments);
            self.world.set_body(result.body);
            self.world.set_rules(result.world_rules);
            self.background_grains = result.grains;
            self.machines = result.machines;
            let local = if result.network_actors.is_empty() {
                Some((result.tools, result.player_impulse_m_s))
            } else {
                // The shared world snapshot is applied once. Only this client's
                // actor-local tool/impulse outcome can change its player state.
                #[cfg(vi_eos)]
                { self.network.as_ref().and_then(|session| result.network_actors.into_iter()
                    .find(|actor| actor.actor == session.local_actor)
                    .map(|actor| (actor.tools, actor.player_impulse_m_s))) }
                #[cfg(not(vi_eos))]
                { None }
            };
            if let Some((tools, impulse)) = local {
            self.player.apply_impulse_m_s(impulse);
            let controls = self.tools.clone();
            #[cfg(any(debug_assertions, test))]
            let mut debug_results = std::mem::take(&mut self.tools.debug_results);
            self.tools = tools;
            #[cfg(any(debug_assertions, test))]
            {
                debug_results.append(&mut self.tools.debug_results);
                self.tools.debug_results = debug_results;
            }
            self.tools.copy_controls_from(&controls);
            }
            self.meteors = result.meteors;
            self.presentation.update(&self.machines,self.tools.drone.position,displayed_alpha);
            self.presentation.clock.publish();
            self.sim.stats = result.stats;
            self.background_active = result.active;
            self.background_tick_ms = result.tick_ms;
            if result.confirmed { self.background_ticks += 1; }
        }
        Ok(())
    }

    /// The simulation worker runs, so commands and hashes can be recorded.
    #[cfg(any(debug_assertions, test))]
    pub(crate) fn recording_ready(&self) -> bool {
        self.worker.is_some()
    }

    /// Asks the worker for a hash of its state after the tick in flight.
    #[cfg(any(debug_assertions, test))]
    pub(crate) fn request_sim_hashes(&mut self) -> Result<std::sync::mpsc::Receiver<crate::sim_worker::StateHashes>> {
        self.worker.as_mut().ok_or_else(|| anyhow::anyhow!("the simulation is not running"))?.request_state_hashes()
    }

    /// Starts an F6 recording into the recordings folder.
    #[cfg(any(debug_assertions, test))]
    pub fn start_recording(&mut self, mode: crate::recording::Mode, ctx: crate::recording::StartContext) -> Result<()> {
        anyhow::ensure!(!self.is_multiplayer(), "Recording a multiplayer session is not supported yet");
        anyhow::ensure!(self.recorder.is_none(), "a recording is already running");
        let dir = crate::recording::store::recordings_dir()?;
        let recorder = crate::recording::Recorder::start(self, mode, ctx, &dir)?;
        log::info!("recording {} started ({})", recorder.name, mode.label());
        self.recorder = Some(recorder);
        Ok(())
    }

    /// Stops the F6 recording and returns its summary.
    #[cfg(any(debug_assertions, test))]
    pub fn stop_recording(&mut self) -> Result<Option<crate::recording::store::Summary>> {
        let Some(recorder) = self.recorder.take() else { return Ok(None) };
        let summary = recorder.finish(self.worker.as_mut())?;
        log::info!("recording {} saved: {} ticks, {} frames", summary.name, summary.ticks, summary.frames);
        Ok(Some(summary))
    }

    /// Replays one recorded tick: submits it and waits until its result is applied, like the
    /// frame loop does a frame or two later.
    #[cfg(any(debug_assertions, test))]
    pub(crate) fn replay_step(&mut self, request: crate::sim_worker::TickRequest) -> Result<()> {
        let before = self.background_ticks;
        self.worker.as_mut().ok_or_else(|| anyhow::anyhow!("the simulation is not running"))?.submit(request)?;
        while self.background_ticks == before {
            self.poll_simulation()?;
            if self.background_ticks == before { std::thread::sleep(std::time::Duration::from_micros(50)); }
        }
        Ok(())
    }

    /// Blocking hash of the state after the last replayed tick.
    #[cfg(any(debug_assertions, test))]
    pub(crate) fn replay_hashes(&mut self) -> Result<crate::sim_worker::StateHashes> {
        self.request_sim_hashes()?.recv().context("the simulation worker stopped")
    }

    fn log_sim_timings(&mut self, timings: SimTimings) {
        if self.sim_timing_log.len() < SIM_TIMING_LOG_CAP {
            self.sim_timing_log.push(timings);
        }
    }

    /// World part of a save: taken at once without a worker, otherwise the worker answers on
    /// the returned channel after its current tick.
    pub(crate) fn capture_world(&mut self) -> Result<std::result::Result<crate::save::WorldCapture, std::sync::mpsc::Receiver<crate::save::WorldCapture>>> {
        let eye = self.player.eye(&self.world);
        let look = self.player.view_dir(&self.world);
        let host = self.is_multiplayer_host();
        match &mut self.worker {
            Some(worker) if host => Ok(Err(worker.request_host_save(eye, look)?)),
            Some(worker) => Ok(Err(worker.request_save(eye, look)?)),
            None => Ok(Ok(crate::save::capture_world(&mut self.world, &mut self.machines, &mut self.tools, eye, look,
                &self.meteors,
            ))),
        }
    }

    /// Simulation ticks finished so far, whether run on the worker thread or inline.
    pub fn completed_ticks(&self) -> u64 {
        self.tick_count + self.background_ticks
    }

    pub fn active_sim_chunks(&self) -> &[u32] {
        if self.worker.is_some() {
            &self.background_active
        } else {
            self.sim.active_chunks()
        }
    }

    /// One simulation tick: tools, flying debris, granular automaton, machines, then the moon
    /// itself (gravity sources, cargo mass, rotation).
    pub fn tick(&mut self, mut tool_input: ToolInput) {
        #[cfg(any(debug_assertions, test))]
        if let Some(scene) = &mut self.cataclysm {
            scene.update(1.0 / SIM_HZ, &FrameInput::default(), self.paused);
            self.time = scene.elapsed;
            self.tick_count = (self.time * SIM_HZ) as u64;
            return;
        }
        self.presentation.seed(&self.machines,self.tools.drone.position);
        self.tick_count += 1;
        let tick_started = Instant::now();
        let mut timings = SimTimings::default();
        if std::mem::take(&mut self.debug_grant_progression_pending) {
            self.machines.grant_all_upgrades_and_buildings();
            self.machines.credits = DEBUG_MAX_CREDITS;
            self.tools.message = Some("Test: upgrades, buildings and maximum credits granted".into());
        }
        for (quota, index) in self.reward_toggles_pending.drain(..) { self.machines.choose_observed_reward(quota, index); }
        for id in self.reward_pickups_pending.drain(..) { self.machines.collect_reward(id, self.player.eye(&self.world), self.player.view_dir(&self.world)); }
        let (eye, look) = self.aim_eye_look();
        tool_input.player_capsule = (!self.player.noclip)
            .then(|| self.player.collider(&self.world));
        for action in self.inventory_actions_pending.drain(..) { self.tools.apply_inventory_action(action, &mut self.machines, &mut self.world); }
        self.world.advance_flights();
        self.tools.apply_tick(
            &mut self.world,
            &mut self.machines,
            self.target,
            eye,
            look,
            tool_input,
            1.0 / SIM_HZ,
            !self.paused,
        );
        timings.tools_ms = tick_started.elapsed().as_secs_f32() * 1000.0;
        if !self.paused {
            let drone_eye = self.player.feet + self.world.up_at(self.player.feet) * (1.5 * vi_core::units::VOXELS_PER_METRE);
            self.tools.step_drone(&mut self.world, drone_eye, look, 1.0 / SIM_HZ);
            let impulse = if self.player.noclip { Vec3::ZERO } else {
                crate::blast::player_impulse(
                    &self.tools.blast_events, self.player.collider(&self.world).center,
                    self.player.up(&self.world), self.world.body().voxel_m(), self.player.config.mass_kg,
                )
            };
            self.player.apply_impulse_m_s(impulse + self.tools.recoil_m_s);
            let dt = 1.0 / SIM_HZ;
            let player_capsule = self.player.collider(&self.world);
            let pressure = self.player.take_foot_pressure();
            if !self.player.noclip && pressure.feet != 0 {
                self.sim.apply_capsule_pressure(&mut self.world, player_capsule, look, pressure);
            }
            if !self.player.noclip {
                self.sim.wake_player_contacts(&mut self.world, player_capsule);
            }
            configure_simulation_area(&mut self.sim, &self.world, &self.machines, self.player.feet);
            let obstacles = crate::sim_worker::granular_obstacles(&self.machines);
            let granular_started = Instant::now();
            if let Some(budget) = self.sim_budget {
                self.sim.step_budgeted_with_obstacles(
                    &mut self.world,
                    self.player.feet,
                    budget,
                    &obstacles,
                );
                timings.granular_ms = granular_started.elapsed().as_secs_f32() * 1000.0;
                let machines_started = Instant::now();
                self.machines.tick_budgeted(
                    &mut self.world,
                    self.player.feet,
                    MachineBudget { max_machines: 1024 },
                );
                timings.machines_ms = machines_started.elapsed().as_secs_f32() * 1000.0;
            } else {
                self.sim
                    .step_with_obstacles(&mut self.world, &obstacles);
                timings.granular_ms = granular_started.elapsed().as_secs_f32() * 1000.0;
                let machines_started = Instant::now();
                self.machines.tick(&mut self.world);
                timings.machines_ms = machines_started.elapsed().as_secs_f32() * 1000.0;
            }
            self.sim.capture_production_wakes(&mut self.world);
            self.meteors.set_observer(self.player.feet);
            if let Some(strike) = self.meteors.step(&mut self.world, dt).last() {
                self.tools.message = Some(crate::meteors::strike_message(strike));
            }
            let debris_started = Instant::now();
            let hit_energy = crate::sim_worker::step_loose_matter(&mut self.world, &self.machines, dt);
            timings.debris_ms = debris_started.elapsed().as_secs_f32() * 1000.0;
            if hit_energy > 0.0 {
                self.tools.suit_hit_count += 1;
                self.tools.suit_hit_energy = hit_energy;
            }
            step_body(
                &mut self.world,
                &self.machines,
                &self.tools,
                self.player.feet,
                &mut self.generator_revision,
                dt,
            );
        }
        let progression = self.machines.progression().clone();
        self.tools.sync_campaign(
            self.machines.campaign().clone(), progression.tool_strength, progression.backpack_capacity_voxels,
            progression.shovel_capacity_voxels, progression.dynamite_energy,
        );
        self.presentation.update(&self.machines,self.tools.drone.position,1.0);
        timings.tick_ms = tick_started.elapsed().as_secs_f32() * 1000.0;
        self.log_sim_timings(timings);
    }

    /// Grains of debris in flight.
    pub fn grain_count(&self) -> usize {
        if self.worker.is_some() {
            self.background_grains
        } else {
            self.world.grain_count()
        }
    }

    /// Test aid: ships off `fraction` of the intact moon's mass without touching the voxels.
    pub fn debug_ship_mass(&mut self, fraction: f64) {
        if self.worker.is_some() {
            self.debug_ship_pending = Some(fraction);
        } else {
            ship_fraction(&mut self.world, fraction);
        }
    }

    /// Test aid: the rocket launches now with whatever it holds.
    pub fn debug_send_rocket(&mut self) {
        if self.worker.is_some() {
            self.debug_send_rocket = true;
        } else {
            self.machines.send_rockets_off();
        }
    }

    /// Debug shortcut: grants every equipment upgrade, unlocks buildings and maximizes credits.
    pub fn debug_grant_all_upgrades_and_buildings(&mut self) {
        self.debug_grant_progression_pending = true;
    }

    pub fn queue_reward_toggle(&mut self, index: usize) {
        self.reward_toggles_pending.push((self.machines.campaign().quota, index));
    }

    /// UI selection latches a stable tangent frame immediately. Camera pitch is
    /// not an input to that frame, including a vertical look at the ground.
    pub(crate) fn select_tool(&mut self, tool: Tool) {
        let old = self.tools.tool;
        self.tools.select(tool);
        if self.tools.tool == tool && (old != tool || self.tools.pose.heading.is_none()) {
            self.latch_build_heading();
        }
    }

    pub(crate) fn latch_build_heading(&mut self) {
        let up = self.player.up(&self.world);
        let (_, look) = self.aim_eye_look();
        let flat = look - up * look.dot(up);
        let forward = if flat.length_squared() > 1e-8 { flat.normalize() } else { self.player.heading };
        self.tools.capture_build_heading(up, forward);
    }

    pub(crate) fn queue_inventory_action(&mut self, action: crate::tools::InventoryAction) { self.inventory_actions_pending.push(action); }

    pub fn menu_open(&self) -> bool { self.build_menu_open || self.rocket_menu_open || self.research_menu_open || self.drone_menu_open || self.machine_menu_cell.is_some() || self.rail_depot_menu.is_some() }

    pub fn drone_in_reach(&self) -> bool {
        let Some(position) = self.tools.drone.position.filter(|_| self.world_campaign().research.drone > 0) else { return false };
        let camera = self.camera();
        let delta = position - camera.position;
        let along = delta.dot(camera.forward);
        let radius = crate::drone::BODY_RADIUS_M * vi_core::units::VOXELS_PER_METRE;
        along >= 0.0 && along <= 3.0 * vi_core::units::VOXELS_PER_METRE
            && (delta - camera.forward * along).length_squared() <= radius * radius
            && self.target.as_ref().is_none_or(|hit| along - radius <= hit.distance)
    }

    pub fn open_drone_menu(&mut self) -> bool {
        if self.menu_open() || !self.drone_in_reach() { return false; }
        self.drone_menu_open = true;
        self.primary_latched = false;
        self.secondary_latched = false;
        true
    }

    /// Place the shared table at the geometric centre of the landing-pad group.
    /// A one-time exact terrain probe puts the feet on the highest ground in the
    /// footprint, not at an average deck height floating above the gap.
    pub(crate) fn refresh_shared_research_table(&mut self) {
        let slots: Vec<_> = self.machines.capsule_slots().collect();
        self.shared_research_table = None;
        let Some(&(base, rotation, _)) = slots.first() else { return };
        if slots.len() < 2 { return; }
        let inverse = rotation.inverse();
        let mut min = Vec3::ZERO;
        let mut max = Vec3::ZERO;
        for (origin, _, _) in &slots {
            let local = inverse * (*origin - base);
            min = min.min(local);
            max = max.max(local);
        }
        let center = self.world.center();
        let midpoint = base + rotation * ((min + max) * 0.5);
        let up = (midpoint - center).normalize();
        let rotation = basis_rotation(up, rotation * Vec3::Z);
        let floor = center + up * top_solid_radius(&self.world, up);
        let mut rise = 0.0f32;
        for x in [-0.8, 0.0, 0.8] { for z in [-0.45, 0.0, 0.45] {
            let direction = (floor - center + rotation * Vec3::new(x, 0.0, z) * VPM).normalize();
            let ground = center + direction * top_solid_radius(&self.world, direction);
            rise = rise.max((ground - floor).dot(up));
        }}
        self.shared_research_table = Some((floor + up * (rise + 0.65 * VPM), rotation));
    }

    /// Solo retains its table beside the original cargo capsule; multiplayer
    /// uses the shared central table once there is more than one landing pad.
    fn research_table(&self) -> Option<(Vec3, glam::Quat, Vec3)> {
        let half = Vec3::new(0.8, 0.65, 0.45) * VPM;
        if let Some((origin, rotation)) = self.shared_research_table { return Some((origin, rotation, half)); }
        let capsule = self.machines.capsule_slots().next().map(|(origin, rotation, _)| (origin, rotation));
        let (origin, rotation) = capsule.or_else(|| self.machines.rocket_placement())?;
        let offset = if capsule.is_some() { Vec3::new(1.65, 0.65, 0.0) } else { Vec3::new(0.0, 0.65, 2.0) };
        Some((origin + rotation * offset * VPM, rotation, half))
    }

    pub fn research_table_in_reach(&self) -> bool {
        if self.arriving() { return false; }
        let Some((center, rotation, half)) = self.research_table() else { return false };
        let camera = self.camera();
        let origin = rotation.inverse() * (camera.position - center);
        let direction = rotation.inverse() * camera.forward;
        let mut near = 0.0_f32;
        let mut far = 3.0 * vi_core::units::VOXELS_PER_METRE;
        for axis in 0..3 {
            if direction[axis].abs() < 1e-6 {
                if origin[axis].abs() > half[axis] { return false; }
            } else {
                let a = (-half[axis] - origin[axis]) / direction[axis];
                let b = (half[axis] - origin[axis]) / direction[axis];
                near = near.max(a.min(b));
                far = far.min(a.max(b));
            }
        }
        near <= far && self.target.as_ref().is_none_or(|hit| near <= hit.distance + 0.05)
    }

    pub fn toggle_research_menu(&mut self) -> bool {
        if !self.research_table_in_reach() { return false; }
        self.research_menu_open = true;
        self.primary_latched = false;
        self.secondary_latched = false;
        true
    }

    pub fn aimed_rail_depot(&self) -> Option<vi_machines::rail::RailEndpoint> {
        let camera = self.camera();
        crate::rail_build::depot_hit(&self.world, &self.machines, self.structure_hit().as_ref(), camera.position, camera.forward)
    }

    pub fn toggle_rail_depot_menu(&mut self) -> bool {
        let Some(endpoint) = self.aimed_rail_depot() else { return false };
        self.rail_depot_menu = Some(endpoint);
        self.primary_latched = false;
        self.secondary_latched = false;
        true
    }

    pub fn machine_in_reach(&self) -> Option<vi_machines::MachineInventory> {
        let hit = self.target?;
        if hit.distance * vi_core::units::WORLD_VOXEL_SIZE_M > 3.0 { return None; }
        self.machines.inventory_at(hit.cell)
    }

    pub fn toggle_machine_menu(&mut self) -> bool {
        if self.machine_menu_cell.take().is_some() { return true; }
        if self.machine_in_reach().is_none() { return false; }
        self.machine_menu_cell = self.target.map(|hit| hit.cell);
        self.primary_latched = false;
        self.secondary_latched = false;
        self.remove_latched = None;
        true
    }

    /// The crosshair is on the rocket hull within three metres, close enough to open its panel.
    pub fn rocket_in_reach(&self) -> bool {
        !self.arriving() && self.tutorial.step != crate::tutorial::Step::Descent && self.target.is_some_and(|hit| {
            self.machines.is_rocket_cell(hit.cell) && hit.distance * vi_core::units::WORLD_VOXEL_SIZE_M <= 3.0
        })
    }

    pub fn aimed_reward(&self) -> Option<(u64, String)> {
        if self.arriving() { return None; }
        let camera = self.camera();
        self.machines.campaign().parcels.iter().filter_map(|parcel| {
            let position = self.machines.parcel_position(parcel.id, 0.0)?;
            let delta = position - camera.position;
            let distance = delta.length();
            if distance * vi_core::units::WORLD_VOXEL_SIZE_M > 3.0 || delta.normalize_or_zero().dot(camera.forward) < 0.97 { return None; }
            if let Some(hit) = &self.target { if hit.distance + 2.0 < distance { return None; } }
            let title = parcel.label();
            Some((distance, parcel.id, title))
        }).min_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, id, title)| (id, title))
    }

    /// E: takes the rock fragment under the crosshair in hand, or puts down the one carried.
    /// `false` when there is neither, so E falls through to other interactions.
    pub fn toggle_carry(&mut self) -> bool {
        if self.arriving() { return false; }
        let (eye, look) = self.aim_eye_look();
        let can = self.tools.held_fragment().is_some()
            || vi_physics::fragments::raycast_fragments(&self.world, eye, look, crate::tools::carry_reach_voxels()).is_some();
        if can { self.carry_pending = true; }
        can
    }

    pub fn pickup_reward(&mut self) -> bool {
        let Some((id, _)) = self.aimed_reward() else { return false };
        if !self.reward_pickups_pending.contains(&id) { self.reward_pickups_pending.push(id); }
        true
    }

    /// Toggles the contextual rocket panel if the crosshair is on its hull within three metres.
    pub fn toggle_rocket_menu(&mut self) -> bool {
        if self.rocket_menu_open {
            self.rocket_menu_open = false;
            return true;
        }
        if !self.rocket_in_reach() {
            return false;
        }
        self.reward_reveal = self.machines.campaign().parcels.iter().map(|p| p.label()).collect();
        self.reward_reveal_started = std::time::Instant::now();
        self.reward_pickups_pending.extend(self.machines.campaign().parcels.iter().map(|p| p.id));
        self.rocket_menu_open = true;
        self.primary_latched = false;
        self.secondary_latched = false;
        self.remove_latched = None;
        true
    }

    /// Earth, the sun and their directions as the spinning moon sees them now.
    pub fn sky(&self) -> SkyLayout {
        let (earth_dir, sun_dir) = self.world.body().sky_directions();
        SkyLayout {
            sun_dir,
            earth_dir,
            earth_radius: self.spawn.sky.earth_radius,
        }
    }

    /// Physical state of the moon around the player.
    pub fn moon_report(&self) -> MoonReport {
        let body = self.world.body();
        let g = self.world.gravity_at(self.player.feet);
        let radial = (self.player.feet - self.world.center()).normalize_or(Vec3::Y);
        let up = self.world.up_at(self.player.feet);
        let spin = body.spin();
        MoonReport {
            mass_fraction: body.mass_fraction(),
            shipped_tonnes: body.shipped_kg() / 1000.0,
            gravity: g.length(),
            gravity_fraction: g.length() / body.reference_gravity(),
            tilt_deg: up.dot(radial).clamp(-1.0, 1.0).acos().to_degrees(),
            spin_period_days: spin.period() / 86_400.0,
            spin_ratio: spin.omega().length() / body.sky().orbit_rate,
            grains: self.grain_count(),
        }
    }

    /// Reach of the crosshair ray: construction goes much farther than hand tools.
    fn aim_reach_m(&self) -> f32 {
        if matches!(self.tools.tool, Tool::Build(_) | Tool::Rail(_)) { BUILD_REACH_M } else { REACH_M }
    }

    pub fn refresh_target(&mut self) {
        if self.operator.is_some() { self.target = None; return; }
        let camera = self.camera();
        let reach = self.aim_reach_m() * vi_core::units::VOXELS_PER_METRE;
        self.target = if matches!(self.tools.tool, Tool::Build(_) | Tool::Rail(_)) || self.remove_zone.is_some() {
            self.structure_hit()
        } else {
            raycast(&self.world, camera.position, camera.forward, reach)
        };
        if let Some(hit) = self.machines.raycast_model(camera.position, camera.forward, reach) {
            if self.target.is_none_or(|terrain| hit.distance < terrain.distance) { self.target = Some(hit); }
        }
    }

    /// Crosshair hit for building and demolition zones. Grains in motion (falling, riding a
    /// belt, thrown out of a machine) are seen through, so a passing stream never grabs the
    /// aim; resting sand still counts as ground.
    fn structure_hit(&self) -> Option<RayHit> {
        let camera = self.camera();
        let materials = &self.materials;
        // Built only once the ray meets loose matter; a frame holds up to tens of thousands of flights.
        let mut moving: Option<std::collections::HashSet<glam::IVec3>> = None;
        let reach = self.aim_reach_m() * vi_core::units::VOXELS_PER_METRE;
        let terrain = raycast_where(&self.world, camera.position, camera.forward, reach, |cell, m| {
            if !materials.is_granular(m) {
                return true;
            }
            let moving = moving.get_or_insert_with(|| self.world.flights().iter().map(|f| f.destination()).collect());
            !moving.contains(&cell)
        });
        let model = self.machines.raycast_model(camera.position, camera.forward, reach);
        match (terrain, model) {
            (Some(a), Some(b)) => Some(if a.distance <= b.distance { a } else { b }),
            (a, b) => a.or(b),
        }
    }

    /// Render fraction of the displayed snapshot segment. The asynchronous
    /// worker's request accumulator is not the age of the result on screen.
    /// A paused simulation shows moves finished, matching the grid.
    pub fn tick_alpha(&self) -> f32 {
        if self.paused {
            1.0
        } else if self.worker.is_some() {
            self.presentation.clock.alpha()
        } else {
            (self.sim_acc * SIM_HZ).clamp(0.0, 1.0)
        }
    }

    /// Aim camera. In first person it is the view itself. In third person the rays start at the
    /// head and run to the point under the screen-centre ray, so the crosshair, the tool's
    /// target and where the body looks all meet at one world point.
    pub fn camera(&self) -> Camera {
        let mut camera = self.base_camera();
        if self.camera_override.is_some() || self.local_arrival_elapsed().is_some() {
            return camera;
        }
        #[cfg(any(debug_assertions, test))]
        if self.cataclysm.is_some() { return camera; }
        let Some((aim, back)) = self.third_person_rig(&self.player) else { return camera };
        let intro = self.intro_player().is_some();
        if intro {
            return camera;
        }
        let view_position = aim - camera.forward * back;
        let point = self.view_ray_point(view_position, camera.forward);
        let head = self.player.eye(&self.world);
        let to_point = point - head;
        // A point right at the head gives no usable direction: keep the view's own.
        if to_point.length() > AIM_MIN_POINT_M * VPM && to_point.dot(camera.forward) > 0.0 {
            camera.position = head + self.player.up(&self.world) * self.tutorial.descent_height().unwrap_or(0.0);
            camera.forward = to_point.normalize();
        }
        camera
    }

    /// World point under the screen centre: the first hit of the view ray, or a far point along
    /// it when nothing is in reach.
    fn view_ray_point(&self, from: Vec3, forward: Vec3) -> Vec3 {
        let far = AIM_FAR_M * VPM;
        let terrain = raycast(&self.world, from, forward, far);
        let model = self.machines.raycast_model(from, forward, far);
        let nearest = match (terrain, model) {
            (Some(a), Some(b)) => Some(if b.distance < a.distance { b } else { a }),
            (a, b) => a.or(b),
        };
        from + forward * nearest.map_or(far, |hit| hit.distance)
    }

    /// Where actions start and which way they point: the aim camera in third person, the eyes
    /// and the view direction otherwise.
    fn aim_eye_look(&self) -> (Vec3, Vec3) {
        if self.arriving() { return (self.player.eye(&self.world), self.player.view_dir(&self.world)); }
        if self.third_person_rig(&self.player).is_some() && self.camera_override.is_none() {
            let camera = self.camera();
            return (camera.position, camera.forward);
        }
        (self.player.eye(&self.world), self.player.view_dir(&self.world))
    }

    fn base_camera(&self) -> Camera {
        #[cfg(any(debug_assertions, test))]
        if let Some(scene) = &self.cataclysm { return scene.camera(); }
        if let Some(camera) = self.camera_override {
            return camera;
        }
        if let Some(camera) = self.multiplayer_arrival_camera() { return camera; }
        if let Some(camera) = self.rig_camera() { return camera; }
        let intro_player = self.intro_player();
        let player = intro_player.as_ref().unwrap_or(&self.player);
        let descent = if intro_player.is_none() { self.tutorial.descent_height().unwrap_or(0.0) } else { 0.0 };
        Camera {
            // Aiming starts at the eyes, or at the shoulder line in third person.
            position: self.third_person_rig(player).map_or_else(|| player.eye(&self.world), |(aim, _)| aim) + player.up(&self.world) * descent,
            forward: player.view_dir(&self.world),
            up: player.up(&self.world),
            fov_y: 75f32.to_radians(),
        }
    }

    /// Ends the active tutorial. A skipped landing still has to settle the capsule,
    /// because `update_tutorial` stops running once the lesson is complete.
    pub fn skip_tutorial(&mut self) {
        use crate::tutorial::Step;
        if self.tutorial.step == Step::Complete { return; }
        if self.worker.is_none() && self.multiplayer_landing.is_none() {
            self.machines.finish_capsule_descent();
        }
        self.tutorial.enter(Step::Complete);
    }

    /// The multiplayer arrival has its own cinematic clock, while solo uses
    /// the original descent step. Skipping the lesson never ends an MP arrival.
    pub(crate) fn tutorial_intro_elapsed(&self) -> Option<f32> {
        if self.tutorial.step == crate::tutorial::Step::Complete || !self.arrival_visible { return None; }
        self.local_arrival_elapsed().or_else(||
            (self.tutorial.step == crate::tutorial::Step::Descent).then_some(self.tutorial.elapsed))
    }

    fn update_tutorial(&mut self, dt: f32) {
        use crate::tutorial::{self, Step};
        let step = self.tutorial.step;
        if self.paused || !self.arrival_visible || self.arriving() || step == Step::Complete { return; }
        self.tutorial.elapsed += dt;
        if self.multiplayer_landing.is_none() && self.worker.is_none() && self.tutorial.capsule_has_landed() {
            self.machines.finish_capsule_descent();
        }
        if self.machines.rocket().is_none() { return; }
        let sold = self.machines.credits > 100.0;
        let next = match step {
            Step::Descent if self.tutorial.elapsed >= tutorial::LANDING_END_S => Some(Step::FindResource),
            Step::FindResource if self.target.is_some_and(|hit| self.world.materials().is_granular(hit.material)) => Some(Step::Inspector),
            Step::Inspector => Some(Step::Shovel),
            Step::Shovel if self.tools.tool == Tool::Shovel => Some(Step::Gather),
            Step::Gather if self.tools.shovel_total() > 0 => Some(Step::Deliver),
            Step::Deliver if sold => Some(Step::Rocket),
            Step::Rocket if self.rocket_menu_open => Some(Step::Upgrade),
            Step::Upgrade if !self.rocket_menu_open => Some(Step::Complete),
            _ => None,
        };
        // Observe the player's action immediately, but retain the current
        // caption until it has finished typing and had its full reading time.
        // A brief aim/open/collect action need not be repeated after the hold.
        if self.tutorial_pending.is_some_and(|(from, _)| from != step) { self.tutorial_pending = None; }
        if let Some(next) = next { self.tutorial_pending = Some((step, next)); }
        let readable = step == Step::Descent || self.tutorial.elapsed >=
            tutorial::reading_time(tutorial::instruction(step, self.machines.cargo_capsule_placement().is_some()));
        if readable {
            if let Some((_, next)) = self.tutorial_pending.take() { self.tutorial.enter(next); }
        }
    }

    /// A visual passenger exits through the open front door. Physics already has the player
    /// standing at the end of that path, outside the hull and clear of the returning ship.
    /// Advances the visual body (torso, head, clips) from the player's current state.
    fn update_body_rig(&mut self, dt: f32, sprinting: bool) {
        let up = self.player.up(&self.world);
        let swing = self.tools.swing_phase(0.0);
        // Third person: the body looks at the point under the crosshair, not parallel to the view,
        // and the aimed arm points at it from its own shoulder.
        let (_, camera_look) = self.aim_eye_look();
        let third = self.third_person_rig(&self.player).is_some() && self.camera_override.is_none();
        let target = self.tools.aim_target();
        let eye = self.player.eye(&self.world);
        let look = if third && target != Vec3::ZERO { (target - eye).try_normalize().unwrap_or(camera_look) } else { camera_look };
        let aim_look = if third && target != Vec3::ZERO {
            let right = look.cross(up).normalize_or_zero();
            let shoulder = eye - up * (0.3 * VPM) + right * (0.2 * VPM);
            (target - shoulder).try_normalize().unwrap_or(Vec3::ZERO)
        } else {
            Vec3::ZERO
        };
        let pitch = look.dot(up).clamp(-1.0, 1.0).asin();
        // A read-only capsule support probe handles voxel slopes whose contact normals
        // fail the physics grounded test. It is not a physics or lockstep input.
        let ground_nearby = !self.player.grounded && !self.player.noclip && !self.player.jetting()
            && !self.scene.avatar().rig.airborne()
            && self.player.can_stand_at(&self.world, self.player.feet);
        self.scene.rig_mut().update(&crate::body_rig::RigInput {
            heading: look,
            up,
            velocity: self.player.velocity / VPM,
            grounded: self.player.grounded,
            sprinting: sprinting && !self.player.noclip,
            ground_nearby,
            jump_count: self.player.jump_count,
            pitch,
            tool: self.tools.tool,
            swing,
            working: self.arm_work > 0.5 && (self.tools.tool != Tool::DrillVacuum || !self.tools.blowing()),
            dashing: self.player.jet_dashing(),
            jetting: self.player.jetting(),
            throw: self.tools.throw_phase(0.0),
            aiming: matches!(self.tools.tool, Tool::Vacuum | Tool::DrillVacuum) && self.arm_work > 0.5,
            orbit: self.third_person && self.orbit_camera && self.camera_override.is_none(),
            crouch: self.player.is_crouching(),
            thrust: self.tools.shovel_thrust(),
            carrying: self.tools.tool == Tool::Shovel && self.tools.shovel_loaded(),
            aim_look,
            dt,
        });
    }

    fn intro_player(&self) -> Option<Player> {
        let descent = self.tutorial.descent_height()?;
        let (origin, rotation) = self.machines.cargo_capsule_placement()?;
        let up = rotation * Vec3::Y;
        let inside = origin + up * (descent + crate::tutorial::CAPSULE_FLOOR_M * VPM);
        let exit = self.tutorial.capsule_exit_progress();
        let walk = (exit / 0.75).min(1.0);
        let walk = walk * walk * (3.0 - 2.0 * walk);
        let turn = ((exit - 0.6) / 0.4).clamp(0.0, 1.0);
        let turn = turn * turn * (3.0 - 2.0 * turn);
        let heading = rotation * glam::Quat::from_rotation_y(turn * std::f32::consts::PI) * Vec3::Z;
        let mut player = Player::new(inside.lerp(self.player.feet, walk), heading, self.player.config);
        player.pitch = SPAWN_PITCH_RAD * (1.0 - exit);
        Some(player)
    }

    /// F5: first person, third person, orbit, and back.
    pub fn cycle_view(&mut self) {
        (self.third_person, self.orbit_camera) = match (self.third_person, self.orbit_camera) {
            (false, _) => (true, false),
            (true, false) => (true, true),
            (true, true) => (false, false),
        };
    }

    /// Name of the current F5 view, for the on-screen message.
    pub fn view_name(&self) -> &'static str {
        match (self.third_person, self.orbit_camera) {
            (false, _) => "Р’РёРґ РѕС‚ РїРµСЂРІРѕРіРѕ Р»РёС†Р°",
            (true, false) => "Р’РёРґ РѕС‚ С‚СЂРµС‚СЊРµРіРѕ Р»РёС†Р°",
            (true, true) => "Р’РёРґ РѕС‚ С‚СЂРµС‚СЊРµРіРѕ Р»РёС†Р°: РѕСЂР±РёС‚Р°",
        }
    }

    /// Free distance along `dir` from `from`, at most `wanted` voxels, short of terrain.
    fn clear_distance(&self, from: Vec3, dir: Vec3, wanted: f32) -> f32 {
        let clearance = THIRD_PERSON_CLEARANCE_M * VPM;
        raycast(&self.world, from, dir, wanted + clearance)
            .map_or(wanted, |hit| (hit.distance - clearance).clamp(0.0, wanted))
    }

    /// Third-person rig as `(aim origin, distance behind it)` in voxels; `None` in first person
    /// and whenever a scripted camera is in charge.
    fn third_person_rig(&self, player: &Player) -> Option<(Vec3, f32)> {
        if self.operator.is_some() || !self.third_person || self.camera_override.is_some() || self.scenario_camera_active() {
            return None;
        }
        let eye = player.eye(&self.world);
        let forward = player.view_dir(&self.world);
        let right = forward.cross(player.up(&self.world)).normalize_or_zero();
        // The orbit view is centred on the body; the plain third person sits over the shoulder.
        let side = if self.orbit_camera { 0.0 } else { self.clear_distance(eye, right, THIRD_PERSON_SIDE_M * VPM) };
        let aim = eye + right * side;
        Some((aim, self.clear_distance(aim, -forward, THIRD_PERSON_BACK_M * VPM)))
    }

    fn player_body_visible(&self, player: &Player) -> bool {
        self.third_person_rig(player).is_some_and(|(_, back)| back >= THIRD_PERSON_MIN_BACK_M * VPM)
    }

    /// The view the player sees, which is `camera()` pulled back in third person. Anything that
    /// projects world points onto the screen uses this; aiming uses `camera()`.
    pub fn view_camera(&self) -> Camera {
        let mut camera = self.base_camera();
        if self.local_arrival_elapsed().is_some() { return camera; }
        let intro_player = self.intro_player();
        if let Some((_, back)) = self.third_person_rig(intro_player.as_ref().unwrap_or(&self.player)) {
            camera.position -= camera.forward * back;
        }
        camera
    }

    /// The camera the frame is rendered from.
    pub fn render_camera(&self) -> Camera {
        self.view_camera()
    }

    /// Placement ghost for the current build tool.
    pub fn preview(&self) -> Option<PreviewBox> {
        if let Some((_, bounds, _)) = self.remove_zone {
            return Some(PreviewBox {
                center: bounds.center,
                half_extents: bounds.half_extents,
                rotation: bounds.rotation,
                valid: false,
                warning: false,
                kind: PreviewKind::Block,
                part_half_extents: Vec3::ZERO,
                parts: [[0.0; 4]; 64],
            });
        }
        if matches!(self.tools.tool, Tool::Rail(_)) {
            let (center, valid) = crate::rail_build::aim_marker(&self.tools, &self.world, &self.machines, self.target.as_ref(), self.player.eye(&self.world), self.player.view_dir(&self.world))?;
            return Some(PreviewBox { center, half_extents: Vec3::splat(0.18 / vi_core::units::WORLD_VOXEL_SIZE_M), rotation: glam::Quat::IDENTITY,
                valid, warning: false, kind: PreviewKind::Block, part_half_extents: Vec3::ZERO, parts: [[0.0; 4]; 64] });
        }
        let plan = self.build_plan()?;

        let spec = plan.line;
        // Preview the exact collider that a click will place, including abrupt terrain changes.
        let obb = self.machines.line_bounds(&spec);
        let verdict = if plan.in_air { BuildVerdict::Forbidden } else { self.build_verdict(&spec) };
        let placements = self.machines.line_placements(&spec);
        let rotation = if spec.kind == vi_machines::MachineKind::Platform { obb.rotation } else { placements.first().map_or(obb.rotation, |p| p.rotation) };
        let mut parts = [[0.0; 4]; 64];
        if spec.kind == vi_machines::MachineKind::Platform {
            for (pair, placement) in parts.chunks_exact_mut(2).zip(&placements) {
                let bounds = self.machines.bounds(placement);
                pair[0] = (rotation.inverse() * (bounds.center - obb.center)).extend(bounds.half_extents.y).to_array();
                // NOTE: support posts are not previewed; probing terrain for every deck each frame lagged large drags.
                pair[1] = [0.0; 4];
            }
        } else {
            for (slot, placement) in parts.iter_mut().zip(&placements) {
                let bounds = self.machines.bounds(placement);
                *slot = (rotation.inverse() * (bounds.center - obb.center)).extend(bounds.half_extents.y).to_array();
            }
        }
        Some(PreviewBox {
            center: obb.center,
            half_extents: obb.half_extents,
            rotation,
            // The collider the placement check and the built hull use, not a drawn stand-in.
            part_half_extents: placements.first().map_or(obb.half_extents, |p| self.machines.bounds(p).half_extents),
            parts,
            valid: verdict != BuildVerdict::Forbidden,
            warning: verdict == BuildVerdict::Warning,
            kind: match spec.kind {
                vi_machines::MachineKind::Rocket | vi_machines::MachineKind::CargoCapsule | vi_machines::MachineKind::Container | vi_machines::MachineKind::Compressor
                | vi_machines::MachineKind::Excavator | vi_machines::MachineKind::MiniExcavator | vi_machines::MachineKind::TunnelDrill
                | vi_machines::MachineKind::Crusher | vi_machines::MachineKind::Collector => PreviewKind::Block,
                vi_machines::MachineKind::Platform => PreviewKind::Platform,
                vi_machines::MachineKind::Drill => PreviewKind::Drill,
            },
        })
    }

    /// Whether the pose may be built, built with a warning, or not at all. Foundations and
    /// belts (soft clearance) cross other buildings with a warning; the rest may not.
    pub fn build_verdict(&self, line: &vi_machines::LineSpec) -> BuildVerdict {
        let soft = match self.tools.surface() {
            Some(_) => self.machines.line_soft_overlap_flat(line),
            None => self.machines.line_soft_overlap(&self.world, line),
        };
        BuildVerdict::from_checks(self.build_check(line), soft)
    }

    /// Hard checks of the hologram. While building is on they are box tests against the averaged
    /// ground, cheap enough to run every frame; the build itself still checks the voxels.
    pub fn build_check(&self, line: &vi_machines::LineSpec) -> Result<(), vi_machines::PlaceError> {
        match self.tools.surface() {
            Some(surface) => self.machines.check_line_flat(&self.world, surface, line),
            None => self.machines.check_line_exact(&self.world, line),
        }
    }

    /// Row and grid alignment state under the crosshair, for the HUD.
    pub fn build_plan(&self) -> Option<crate::build::BuildPlan> {
        self.tools.build_plan(
            &self.world,
            &self.machines,
            self.target.as_ref(),
            self.player.eye(&self.world),
            self.player.view_dir(&self.world),
        )
    }

    /// The jetpack of the current level, `None` until its card has been taken.
    fn jetpack(&self) -> Option<Jetpack> {
        let level = self.world_campaign().jetpack;
        let spec = self.machines.progression().jetpack.get((level as usize).checked_sub(1)?)?;
        Some(Jetpack { fill_s: spec.fill_s, lift_m_s2: spec.lift_m_s2, max_rise_m_s: spec.max_rise_m_s })
    }

    /// What the right hand holds, with the tool's level and the portion on a shovel blade.
    fn held_tool(&self, swing: Option<f32>) -> HeldTool {
        let tool = self.tools.tool;
        HeldTool {
            tool,
            fill: self.tools.backpack_fill(),
            working: self.arm_work > 0.5 && self.tools.intake_available() && !self.tools.blowing(),
            time: self.time,
            swing,
            visual_swing: None,
            level: self.tools.tool_level(tool),
            payload: self.tools.shovel_payload().map(|(material, fill)| (u32::from(material), fill)),
        }
    }

    fn viewmodel_pose(&self, held: HeldTool) -> crate::player_model::ViewmodelPose {
        let camera = self.view_camera();
        let idle = crate::player_model::ViewmodelPose::new(camera, held, self.arm_work,
            self.player.walk_phase, self.player.walk_amount, self.tools.throw_phase(0.0), self.tools.shovel_thrust());
        if self.tools.blowing() || (!self.tools.intake_available() && held.swing.is_none()) {
            return idle;
        }
        let weight = if held.swing.is_some() { 1.0 } else { (self.viewmodel_work * 1.5).clamp(0.0, 1.0) };
        if weight < 0.02 { return idle; }
        let (eye, look) = self.aim_eye_look();
        let Some((point, normal)) = self.tools.viewmodel_work_surface(&self.world, self.target.as_ref(), eye, look) else { return idle; };
        let basis = idle.working_basis(normal);
        let mut work = idle;
        work.basis = basis;
        let swing = work.held.visual_swing.unwrap_or_default();
        // Keep the cutting end at the selected surface at impact; lift it
        // out for recovery instead of allowing the head to clip into rock.
        let clearance = (0.025 + swing.lift.max(0.0)) * VPM;
        let contact = point + normal.normalize_or(basis.up) * clearance;
        let end = self.scene.avatar().model.viewmodel_work_point(work);
        work.basis.origin = contact - end;
        idle.blend_to_work(camera, work.basis, weight)
    }

    /// Frame of the tool in the player's hand as the suit model shows it, which the simulation
    /// uses for the tool's working point.
    fn tool_anchor(&self) -> Option<Basis> {
        let held = self.held_tool(self.tools.swing_phase(0.0));
        let pose = ModelPose { time: self.time, work: self.arm_work, held: Some(held) };
        if matches!(held.tool, Tool::Vacuum | Tool::DrillVacuum) {
            // The mouth is where the drawn model's nozzle is, so particles and the vortex meet there.
            if let Some((mouth, axis)) = self.vacuum_mouth() {
                let up = self.player.up(&self.world);
                let side = axis.cross(up).try_normalize().unwrap_or(axis.any_orthonormal_vector());
                let basis_up = side.cross(axis).normalize();
                let mut basis = Basis { origin: Vec3::ZERO, right: side, up: basis_up, forward: axis };
                let point = tool_model::working_point(held.tool, held.level);
                basis.origin = mouth - basis.point(point);
                return Some(basis);
            }
        }
        let hand = self.scene.avatar().model.hand_basis(&self.player, &self.world, pose);
        let mut basis = tool_model::held_basis(hand, held.tool, held.swing);
        if held.tool == Tool::Shovel {
            // Intake and pour work at the drawn blade, not at the box model's blade.
            if let Some(blade) = self.shovel_blade_point() {
                basis.origin += blade - basis.point(tool_model::working_point(Tool::Shovel, held.level));
            }
        }
        Some(basis)
    }

    /// Centre of the animated shovel's blade, world voxels.
    fn shovel_blade_point(&self) -> Option<Vec3> {
        let pose = self.scene.avatar().rig.pose();
        let body = self.scene.avatar().model.body_instance(&self.player, &self.world, &pose, true);
        let shovel = self.scene.avatar().model.tool_instance(&body, &pose, Tool::Shovel, true)?;
        Some(self.scene.avatar().model.shovel_blade_point(&shovel))
    }

    /// Nozzle position and direction of the vacuum in the player's hands, world voxels.
    fn vacuum_mouth(&self) -> Option<(Vec3, Vec3)> {
        let pose = self.scene.avatar().rig.pose();
        let body = self.scene.avatar().model.body_instance(&self.player, &self.world, &pose, true);
        if self.tools.tool == Tool::DrillVacuum {
            self.scene.avatar().model.drill_vacuum_mouth(&body, &pose)
        } else { self.scene.avatar().model.vacuum_mouth(&body, &pose) }
    }

    /// Special-purpose boxes (markers and meteor rock/plasma) stay in the object pass.
    /// The rest are drawn as ordinary glTF models.
    pub fn overlay_instances(&self) -> Vec<ObjectInstance> {
        self.object_instances().into_iter().filter(ObjectInstance::uses_object_pass).collect()
    }

    /// Boxes for the object pass: buildings, the player's tool, and thrown dynamite.
    pub fn object_instances(&self) -> Vec<ObjectInstance> {
        self.object_instances_with_held(true)
    }

    pub fn light_cube_emitters(&self) -> Vec<(Vec3, u8)> {
        self.tools.light_cubes.iter().map(|cube| {
            let level = crate::tools::LIGHT_CUBE_BRIGHTNESS[(cube.level.clamp(1, 4) - 1) as usize];
            (cube.visual_position(self.tick_alpha()), if tool_model::beacon_dim(cube.remaining_seconds()) { level / 2 } else { level })
        }).collect()
    }

    /// Boxes of the held tool. With a visible `body` the hand frame comes from its animation and
    /// tools that have their own model are not drawn here.
    fn append_held_tool(&self, objects: &mut Vec<ObjectInstance>, body: Option<&vi_render::ModelInstance>) {
        let mut held = self.held_tool(self.tools.swing_phase(0.0));
        // Contact sounds and the visible strike share the authoritative simulation phase.
        if !matches!(held.tool, Tool::Pickaxe | Tool::Shovel) {
            held.visual_swing = Some(self.hand_swing);
        }
        let pose = ModelPose { time: self.time, work: self.arm_work, held: Some(held) };
        let hand = match body {
            Some(_) if PlayerModel::has_hand_model(held.tool) => return,
            Some(body) => self.scene.avatar().model.body_hand_basis(body),
            None => self.scene.avatar().model.hand_basis(&self.player, &self.world, pose),
        };
        self.tool_palette.append_held(objects, hand, held);
    }

    /// Rock fragments for the ray-marched pass: each is its own voxel grid plus the pose
    /// interpolated between ticks, nearest the eye first. The renderer uploads a grid once per
    /// shape (it changes only when a fragment splits); moving a body only moves its box.
    /// At most [`MAX_DRAWN_FRAGMENTS`] are drawn.
    pub fn debris_bodies(&self) -> Vec<vi_render::DebrisBody> {
        #[cfg(any(debug_assertions, test))]
        if self.cataclysm.is_some() { return Vec::new(); }
        let alpha = self.tick_alpha();
        let eye = self.aim_eye_look().0;
        let mut bodies: Vec<(f32, vi_render::DebrisBody)> = self.world.fragments().iter().map(|fragment| {
            let (position, rotation) = fragment.interpolated(alpha);
            (position.distance_squared(eye), vi_render::DebrisBody {
                shape: fragment.shape.clone(), position, rotation, seed: fragment.id as u32,
            })
        }).collect();
        if bodies.len() > MAX_DRAWN_FRAGMENTS {
            bodies.select_nth_unstable_by(MAX_DRAWN_FRAGMENTS, |a, b| a.0.total_cmp(&b.0));
            bodies.truncate(MAX_DRAWN_FRAGMENTS);
        }
        bodies.sort_by(|a, b| a.0.total_cmp(&b.0));
        bodies.into_iter().map(|(_, body)| body).collect()
    }

    fn object_instances_with_held(&self, include_held: bool) -> Vec<ObjectInstance> {
        #[cfg(any(debug_assertions, test))]
        if let Some(scene) = &self.cataclysm { return scene.sand_instances(); }
        let mut objects: Vec<ObjectInstance> = self
            .machines
            .visuals_with_models(self.tick_alpha())
            .into_iter()
            .map(|v| ObjectInstance {
                center: v.obb.center.to_array(),
                block: v.block,
                half_extents: v.obb.half_extents.to_array(),
                material: v.material as u32,
                rotation: v.obb.rotation.to_array(),
            })
            .collect();
        for cart in self.machines.rails().carts() {
            if matches!(cart.phase, vi_machines::rail::RailCartPhase::Parked { .. }) { continue; }
            let Some(pose) = self.presentation.cart_pose(&self.machines,cart,self.tick_alpha()) else { continue };
            let scale = vi_core::units::RAIL_SCALE * vi_core::units::VOXELS_PER_METRE;
            let total: u32 = cart.cargo.values().copied().sum();
            let slots = total.div_ceil(8).min(8) as usize;
            let wrap = self.world.materials().id("machine_dark").map(u32::from).unwrap_or(0);
            for slot in 0..slots {
                let sample = ((slot as u32 * 2 + 1) * total) / (slots as u32 * 2);
                let mut cumulative = 0u32;
                let Some((&material, _)) = cart.cargo.iter().find(|(_, count)| {
                    cumulative += **count;
                    sample < cumulative
                }) else { continue };
                let x = if slot % 2 == 0 { -0.024 } else { 0.024 };
                let z = -0.075 + (slot / 2) as f32 * 0.045;
                let local = Vec3::new(x, 0.122, z - 0.097_225) * scale;
                let center = pose.position + pose.rotation * local;
                objects.push(ObjectInstance {
                    center: center.to_array(),
                    half_extents: (Vec3::new(0.021, 0.022, 0.020) * scale).to_array(),
                    rotation: pose.rotation.to_array(),
                    material: material as u32,
                    block: 0.0,
                });
                objects.push(ObjectInstance {
                    center: (center + pose.rotation * Vec3::Y * (0.0221 * scale)).to_array(),
                    half_extents: (Vec3::new(0.0211, 0.0004, 0.002) * scale).to_array(),
                    rotation: pose.rotation.to_array(),
                    material: wrap,
                    block: 0.0,
                });
            }
        }
        if let Some((center, rotation, half)) = self.research_table() {
            if let Some(frame) = self.world.materials().id("machine_frame") {
                let accents = self.world.materials().id("drone_orange").unwrap_or(frame);
                let panel = self.world.materials().id("light_cube_green").unwrap_or(accents);
                let mut part = |local: Vec3, size: Vec3, material: u8| {
                    objects.push(ObjectInstance { center: (center + rotation * local * VPM).to_array(),
                        half_extents: (size * (0.5 * VPM)).to_array(), rotation: rotation.to_array(), material: material as u32, block: 0.0 });
                };
                // Four visible legs, slab, lower brace and an illuminated desktop terminal.
                for x in [-0.61, 0.61] { for z in [-0.30, 0.30] {
                    part(Vec3::new(x, -0.22, z), Vec3::new(0.12, 0.86, 0.12), frame);
                    part(Vec3::new(x, -0.61, z), Vec3::new(0.22, 0.08, 0.22), accents);
                }}
                part(Vec3::new(0.0, 0.16, 0.0), Vec3::new(1.60, 0.16, 0.90), frame);
                part(Vec3::new(0.0, 0.255, 0.0), Vec3::new(1.48, 0.03, 0.78), accents);
                part(Vec3::new(0.0, -0.32, 0.0), Vec3::new(1.25, 0.10, 0.14), frame);
                part(Vec3::new(0.37, 0.40, -0.20), Vec3::new(0.48, 0.28, 0.34), frame);
                part(Vec3::new(0.37, 0.55, -0.20), Vec3::new(0.38, 0.02, 0.25), panel);
                let _ = half; // interaction and collision use the complete table envelope.
            }
        }
        // Fallback: the cube, only when the drone model did not load.
        if let Some(position) = self.tools.drone.position.filter(|_| self.world_campaign().research.drone > 0 && self.drone_model().is_none()) {
            let position = self.presentation.drone_position(position,self.tick_alpha());
            if let Some(material) = self.world.materials().id("drone_orange") {
                let half = crate::drone::BODY_HALF_EXTENTS_M * vi_core::units::VOXELS_PER_METRE;
                let up = self.world.up_at(position);
                let heading = self.player.heading;
                let rotation = if heading.cross(up).length_squared() > 1e-6 { basis_rotation(up, heading) } else { glam::Quat::IDENTITY };
                objects.push(ObjectInstance { center: position.to_array(), half_extents: half.to_array(), rotation: rotation.to_array(), material: material as u32, block: 0.0 });
            }
        }
        for cube in &self.tools.light_cubes {
            let position = cube.visual_position(self.tick_alpha());
            self.tool_palette.append_beacon(&mut objects, position, self.world.up_at(position), cube.remaining_seconds());
        }
        if include_held && self.camera_override.is_none() && !self.tools_hidden_in_air() && self.local_arrival_elapsed().is_none() {
            self.append_held_tool(&mut objects, None);
        }
        let (eye, look) = self.aim_eye_look();
        if self.tools.tool == Tool::Build(vi_machines::MachineKind::Platform) {
            let slot = self.target.as_ref().and_then(|h| self.machines.platform_aim(&self.world, h.cell, h.point, h.normal));
            for v in slot.iter().flat_map(|slot| self.machines.platform_zones(slot)) {
                objects.push(ObjectInstance {
                    center: v.obb.center.to_array(),
                    block: v.block,
                    half_extents: v.obb.half_extents.to_array(),
                    material: v.material as u32,
                    rotation: v.obb.rotation.to_array(),
                });
            }
        }
        if let Some((center, normal, radius)) = self.tools.dig_marker(&self.world, self.target.as_ref(), eye, look) {
            self.tool_palette.append_dig_marker(&mut objects, center, normal, radius);
        }
        self.tool_palette.append_dynamite(&mut objects, &self.tools.dynamites, self.tick_alpha());
        for &(basis, held) in &self.showcase {
            self.tool_palette.append_held(&mut objects, basis, held);
        }
        for parcel in &self.machines.campaign().parcels {
            let Some(position) = self.machines.parcel_position(parcel.id, self.tick_alpha()) else { continue };
            let rotation = self.machines.rocket_placement().map_or(glam::Quat::IDENTITY, |(_, r)| r)
                * glam::Quat::from_rotation_y(parcel.id as f32 * 0.7);
            if let vi_machines::Reward::Building(kind) = parcel.reward {
                let parts = self.machines.reward_building_visuals(kind);
                let lo = parts.iter().fold(Vec3::splat(f32::INFINITY), |a, v| a.min(v.obb.center - v.obb.half_extents));
                let hi = parts.iter().fold(Vec3::splat(f32::NEG_INFINITY), |a, v| a.max(v.obb.center + v.obb.half_extents));
                let center = (lo + hi) * 0.5;
                for part in parts { objects.push(ObjectInstance { center: (position + rotation * (part.obb.center - center)).to_array(),
                    half_extents: part.obb.half_extents.to_array(), rotation: (rotation * part.obb.rotation).to_array(), material: part.material as u32, block: 0.0 }); }
            } else {
                self.tool_palette.append_reward(&mut objects, parcel.reward, parcel.level.unwrap_or(1), position, rotation);
            }
        }
        self.tool_palette.append_meteors(&mut objects, &self.meteors.active, self.time, self.tick_alpha());
        for (_, pose) in self.multiplayer_entry_poses() { ToolPalette::append_capsule_wake(&mut objects, pose, self.time); }
        objects
    }

    /// One world-space vortex per receiver, attached to its physical mouth.
    pub fn suction_funnels(&self) -> Vec<crate::suction::Funnel> {
        use crate::suction::Funnel;
        let settings = crate::suction::settings();
        let mut funnels = Vec::new();
        if self.camera_override.is_none() {
            let mut held = self.held_tool(self.tools.swing_phase(0.0));
            // Contact sounds and the visible strike share the authoritative simulation phase.
            if !matches!(held.tool, Tool::Pickaxe | Tool::Shovel) {
                held.visual_swing = Some(self.hand_swing);
            }
            if matches!(held.tool, Tool::Vacuum | Tool::DrillVacuum) && held.working {
                // Only the rendered vortex follows the camera tool. The
                // authoritative intake/flight origin in tool_anchor is unchanged.
                let view_mouth = (self.operator.is_none() && !self.player_body_visible(&self.player))
                    .then(|| self.scene.avatar().model.viewmodel_mouth(self.viewmodel_pose(held))).flatten();
                let (mouth, axis) = view_mouth.or_else(|| self.vacuum_mouth()).unwrap_or_else(|| {
                    let pose = ModelPose { time: self.time, work: self.arm_work, held: Some(held) };
                    tool_model::held_mouth(self.scene.avatar().model.hand_basis(&self.player, &self.world, pose), held)
                });
                let mut funnel = Funnel::new(mouth, axis, tool_model::suction_mouth_radius(held.tool, held.level), settings.length, settings.far_radius);
                funnel.id = 1;
                for f in self.world.flights().iter().filter(|f| f.tag == vi_world::FLIGHT_TAG_INTAKE) {
                    let t = ((f.age as f32 + self.tick_alpha()) / f.duration.max(1) as f32).clamp(0.0, 1.0);
                    let position = f.from.lerp(f.to, t) + Vec3::splat(0.5);
                    let velocity = (f.to - f.from) / f.duration.max(1) as f32 * SIM_HZ;
                    funnel.add_influence(position, velocity);
                }
                funnels.push(funnel);
            }
        }
        for &(basis, held) in &self.showcase {
            if matches!(held.tool, Tool::Vacuum | Tool::DrillVacuum) && held.working {
                let (mouth, axis) = tool_model::held_mouth(basis, held);
                let mut funnel = Funnel::new(mouth, axis, tool_model::suction_mouth_radius(held.tool, held.level), settings.length, settings.far_radius);
                funnel.id = 100 + funnels.len() as u64;
                for f in self.world.flights().iter().filter(|f| f.tag == vi_world::FLIGHT_TAG_INTAKE
                    && (f.to + Vec3::splat(0.5)).distance_squared(mouth) < 4.0) {
                    let t = ((f.age as f32 + self.tick_alpha()) / f.duration.max(1) as f32).clamp(0.0, 1.0);
                    funnel.add_influence(f.from.lerp(f.to, t) + Vec3::splat(0.5),
                        (f.to - f.from) / f.duration.max(1) as f32 * SIM_HZ);
                }
                funnels.push(funnel);
            }
        }
        if let Some((origin, rotation)) = self.machines.rocket_placement() {
            for f in self.world.flights().iter().filter(|f| f.tag == vi_world::FLIGHT_TAG_ROCKET) {
                let mouth = f.to + Vec3::splat(0.5);
                let local = rotation.conjugate() * (mouth - origin);
                let outward = if local.x.abs() > local.z.abs() { Vec3::X * local.x.signum() } else { Vec3::Z * local.z.signum() };
                let index = funnels.iter().position(|existing: &Funnel| existing.mouth.distance_squared(mouth) < 0.25);
                let index = index.unwrap_or_else(|| {
                    let mut funnel = Funnel::new(mouth, rotation * outward, 2.5, settings.length * (2.0 / 3.0), settings.far_radius);
                    let cell = local.round().as_ivec3();
                    funnel.id = 1000 + (cell.x as u32 as u64).wrapping_mul(73856093)
                        ^ (cell.y as u32 as u64).wrapping_mul(19349663)
                        ^ (cell.z as u32 as u64).wrapping_mul(83492791);
                    funnels.push(funnel);
                    funnels.len() - 1
                });
                let t = ((f.age as f32 + self.tick_alpha()) / f.duration.max(1) as f32).clamp(0.0, 1.0);
                let position = f.from.lerp(f.to, t * t) + Vec3::splat(0.5);
                let velocity = (f.to - f.from) / f.duration.max(1) as f32 * SIM_HZ * (2.0 * t);
                funnels[index].add_influence(position, velocity);
            }
        }
        funnels
    }

    /// Lays the launch pad with the cargo rocket just ahead of the spawn point and stands the
    /// player on the pad, facing the rocket. Call before the background simulation starts.
    #[cfg(any(debug_assertions, test))]
    pub fn install_launch_site(&mut self) {
        self.install_site(false);
    }

    #[cfg(any(test, vi_eos))]
    pub(crate) fn install_multiplayer_starting_capsule(&mut self, tutorial_enabled: bool) {
        self.multiplayer_tutorial_enabled = Some(tutorial_enabled);
        if self.install_site(true) {
            self.tools.select(Tool::Empty);
            self.tutorial.enter(if tutorial_enabled { crate::tutorial::Step::FindResource } else { crate::tutorial::Step::Complete });
        }
    }

    pub fn install_starting_capsule(&mut self) {
        if self.install_site(true) {
            self.tutorial = crate::tutorial::Tutorial::start();
            self.tools.select(Tool::Empty);
        }
    }

    fn install_site(&mut self, capsule: bool) -> bool {
        let up = self.spawn.frame.up;
        let floor = self.world.center() + up * top_solid_radius(&self.world, up);
        // A bay faces the player.
        let rotation = basis_rotation(up, -self.spawn.frame.north);
        let result = if capsule {
            self.machines.place_crater_capsule_site(&mut self.world, floor, rotation)
        } else {
            self.machines.place_crater_launch_site(&mut self.world, floor, rotation)
        };
        match result {
            Ok(_) => self.stand_at_rocket(),
            Err(e) => {
                log::warn!("no room for the launch site: {e:?}");
                false
            }
        }
    }

    /// Where the player starts on the pad, facing the rocket: feet (world voxels), heading and
    /// view pitch. `None` without a rocket.
    pub fn rocket_stand(&self) -> Option<(Vec3, Vec3, f32)> {
        let m = |metres: f32| metres / vi_core::units::WORLD_VOXEL_SIZE_M;
        let (origin, rotation) = self.machines.rocket_placement()?;
        let (distance, pitch) = if self.machines.cargo_capsule_placement().is_some() { (2.0, 0.0) } else { (PLAYER_BEHIND_M, SPAWN_PITCH_RAD) };
        // The rocket's own axes: in near-zero gravity the local up is no guide.
        let back = rotation * Vec3::Z;
        let feet = origin + back * m(distance) + rotation * Vec3::Y * m(0.05);
        Some((feet, -back, pitch))
    }

    /// Puts the player on the pad facing the rocket, at rest. Returns `false` without a rocket.
    pub fn stand_at_rocket(&mut self) -> bool {
        let Some((feet, heading, pitch)) = self.rocket_stand() else { return false };
        self.player = Player::new(feet, heading, self.player.config);
        self.player.pitch = pitch;
        self.refresh_player_colliders();
        true
    }

    /// Hands the current model collision boxes to the player; needed before any standing check
    /// that happens outside the regular update.
    fn refresh_player_colliders(&mut self) {
        self.refresh_player_colliders_at(self.player.feet);
    }

    /// Build the same collision set around a prospective destination.
    fn refresh_player_colliders_at(&mut self, feet: Vec3) {
        let mut colliders: Vec<_> = self.machines.model_colliders().map(|bounds| vi_core::shape::OrientedBox {
            center: bounds.center,
            axes: [bounds.rotation * Vec3::X, bounds.rotation * Vec3::Y, bounds.rotation * Vec3::Z],
            half: bounds.half_extents,
        }).collect();
        if let Some((center, rotation, half)) = self.research_table() {
            colliders.push(vi_core::shape::OrientedBox { center, axes: [rotation * Vec3::X, rotation * Vec3::Y, rotation * Vec3::Z], half });
        }
        // Rock fragments near the player block movement by their bounding boxes.
        let reach = FRAGMENT_COLLIDER_REACH_M * vi_core::units::VOXELS_PER_METRE;
        colliders.extend(self.world.fragments().iter()
            .filter(|f| !f.held && f.position.distance(feet) < reach + f.shape.radius && f.shape.count >= FRAGMENT_COLLIDER_MIN_VOXELS)
            .map(vi_physics::fragments::fragment_box));
        self.player.set_building_colliders(colliders);
        self.player.set_wheel_colliders(self.machines.excavator_wheel_colliders().collect());
    }

    /// Search the deck for a supported position with room for a standing player.
    fn stand_at_free_pad(&mut self) -> bool {
        self.refresh_player_colliders();
        let Some((origin, rotation)) = self.machines.rocket_placement() else { return false };
        let (preferred_z, pitch) = if self.machines.cargo_capsule_placement().is_some() { (3, 0.0) } else { (4, SPAWN_PITCH_RAD) };
        let scale = vi_core::units::VOXELS_PER_METRE;
        let mut candidates = Vec::new();
        for x in -6_i32..=6 {
            for z in -6_i32..=6 {
                if x.abs() + z.abs() > 9 { continue; }
                candidates.push((x, z));
            }
        }
        candidates.sort_by_key(|&(x, z)| x * x + (z - preferred_z) * (z - preferred_z));
        for (x, z) in candidates {
            for height in [0.05, 0.15, 0.25] {
                let feet = origin + rotation * Vec3::new(x as f32, height, z as f32) * scale;
                if self.player.can_stand_at(&self.world, feet) {
                    self.player = Player::new(feet, -(rotation * Vec3::Z), self.player.config);
                    self.player.pitch = pitch;
                    self.refresh_player_colliders();
                    return true;
                }
            }
        }
        false
    }

    /// NOTE: helper from the uncommitted tree that committed `save.rs` already calls; added only
    /// so this branch compiles.
    pub(crate) fn player_is_outside_moon(&self) -> bool {
        self.player.feet.distance_squared(self.world.center()) > self.world.body().mean_radius().powi(2)
    }

    /// The player dies on leaving the planet's pull and respawns on the launch pad. Retries
    /// every frame while no pad spot is free.
    fn update_space_death(&mut self) {
        if self.paused || self.player.noclip
            || self.moon_report().gravity_fraction >= SPACE_DEATH_GRAVITY_FRACTION {
            return;
        }
        if self.stand_at_free_pad() {
            self.tools.message = Some("Р’С‹ РїРѕРіРёР±Р»Рё РІ РѕС‚РєСЂС‹С‚РѕРј РєРѕСЃРјРѕСЃРµ. Р’РѕР·СЂРѕР¶РґРµРЅРёРµ РЅР° РїР»Р°С‚С„РѕСЂРјРµ.".into());
        }
    }

    /// Depth below the local surface in metres (negative above ground).
    pub fn depth_m(&self, p: Vec3) -> f32 {
        let v = p - self.world.center();
        let surface = self.world.generator().surface_radius(v);
        (surface - v.length()) * vi_core::units::WORLD_VOXEL_SIZE_M
    }

    /// Fraction of the sun disk visible from `eye`: a centre ray plus a ring of rays across the
    /// disk, so glare fades smoothly as the sun slips behind a ridge.
    pub fn sun_visibility(&self, eye: Vec3) -> f32 {
        let sun = self.sky().sun_dir;
        let size = self.world.size_voxels() as f32;
        // Distance to where the ray leaves the world box; nothing can block it beyond that.
        let inv = sun.recip();
        let ta = (Vec3::ZERO - eye) * inv;
        let tb = (Vec3::splat(size) - eye) * inv;
        let exit = ta.max(tb).min_element();
        if exit <= 0.0 {
            return 1.0;
        }
        let side = sun.any_orthonormal_vector();
        let side2 = sun.cross(side);
        let radius = vi_render::SUN_ANGULAR_RADIUS * 0.8;
        let mut visible = 0;
        let samples = 9;
        for i in 0..samples {
            let dir = if i == 0 {
                sun
            } else {
                let a = i as f32 / (samples - 1) as f32 * std::f32::consts::TAU;
                (sun + (side * a.cos() + side2 * a.sin()) * radius).normalize()
            };
            if raycast(&self.world, eye, dir, exit).is_none() {
                visible += 1;
            }
        }
        visible as f32 / samples as f32
    }

    /// Moves the eye adaptation towards the light at `eye`. `sky_level` is the sky light (0..1)
    /// from the renderer's light field, `None` while it is not loaded. Not called by headless
    /// captures, which keep the neutral exposure.
    pub fn update_exposure(&mut self, dt: f32, eye: Vec3, sky_level: Option<f32>, sun_visibility: f32) {
        let up = (eye - self.world.center()).normalize_or_zero();
        // Daylight fades in over the first ~11 degrees of sun elevation.
        let day = ((self.sky().sun_dir.dot(up) + 0.05) / 0.25).clamp(0.0, 1.0);
        self.eye.update(dt, sky_level, sun_visibility, day);
    }

    /// Current smoothed exposure multiplier.
    pub fn exposure(&self) -> f32 {
        self.eye.exposure()
    }

    pub fn scene_params(&self, show_active: bool) -> SceneParams {
        self.scene_params_for_camera(show_active, &self.camera())
    }

    /// Highlight visible groups of any material, or clear the explicit highlight with `None`.
    /// When cleared, an active tutorial can still request its own material.
    pub fn highlight_voxels(&mut self, material: Option<vi_core::MaterialId>) {
        self.voxel_highlight = material;
    }

    pub fn highlighted_voxels(&self) -> Option<vi_core::MaterialId> {
        self.voxel_highlight.or_else(|| if !self.arriving() && matches!(self.tutorial.step, crate::tutorial::Step::FindResource | crate::tutorial::Step::Inspector | crate::tutorial::Step::Shovel | crate::tutorial::Step::Gather) {
            self.world.materials().id("regolith")
        } else { None })
    }

    pub fn scene_params_for_camera(&self, show_active: bool, camera: &Camera) -> SceneParams {
        let sky = self.sky();
        let build = matches!(self.tools.tool, Tool::Build(_) | Tool::Rail(_));
        let dig_area = self.tools.dig_radius(self.target.as_ref()).is_some();
        SceneParams {
            helmet_visible: self.graphics.player_model_visible && self.camera_override.is_none() && !self.scenario_camera_active()
                && !self.third_person, flashlight: self.flashlight,
            sun_dir: sky.sun_dir,
            sun_intensity: 1.2, exposure: self.eye.exposure(),
            sun_visibility: self.sun_visibility(camera.position),
            earth_dir: sky.earth_dir,
            earth_radius: sky.earth_radius,
            earth_rotation: (self.world.body().spin().time() * std::f64::consts::TAU / 86_400.0).rem_euclid(std::f64::consts::TAU) as f32,
            voxel_highlight: self.highlighted_voxels(),
            highlight: if build || dig_area || self.remove_zone.is_some() {
                None
            } else {
                self.target.map(|h| h.cell)
            },
            preview: if self.remove_zone.is_some() || (build && !(matches!(self.tools.tool, Tool::Rail(crate::tools::RailTool::Track | crate::tools::RailTool::Corner)) && self.tools.rail_start.is_some()) && !self.build_plan().is_some_and(|plan| {
                let placements = self.machines.line_placements(&plan.line);
                !placements.is_empty() && placements.into_iter().all(|p| self.machine_models.preview(p).is_some())
            })) { self.preview() } else { None },
            show_flagged_chunks: show_active,
            time: self.time,
            tick_alpha: self.tick_alpha(),
        }
    }
}

mod rig_control;
