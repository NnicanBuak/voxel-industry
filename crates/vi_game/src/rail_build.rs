//! Monorail aiming and construction. A preview is made with the same authoritative plan used by a click.
use glam::Vec3;
use vi_core::units::RAIL_SCALE;
use vi_machines::MachineSystem;
use vi_machines::rail::{RailBuild, RailEndpoint, RailLane, RailPlan};
use vi_machines::rail_geometry::{RailAnchor, RailMode, RailPath};
use vi_world::{RayHit, VoxelWorld};
use crate::tools::{RailTool, Tool, ToolInput, Toolbelt};
use crate::build_pose::BUILD_REACH_M;

const SNAP_M: f32 = 0.30 * RAIL_SCALE;
// Building connections are intentionally more forgiving than removal or cart aiming.
const CONNECTION_SNAP_M: f32 = 0.45 * RAIL_SCALE;
const AXIS_M: f32 = crate::rail_models::SUPPORT_AXIS_M;

fn rotate_ground(end: RailEndpoint, pivot: Option<Vec3>, yaw: f32) -> RailEndpoint {
    let RailEndpoint::Ground { mut anchor } = end else { return end };
    let rotation = glam::Quat::from_axis_angle(anchor.up, yaw);
    anchor.outward = rotation * anchor.outward;
    if let Some(start) = pivot {
        anchor.position = start + rotation * (anchor.position - start);
    }
    RailEndpoint::Ground { anchor }
}

fn corner_anchors(mut start: RailAnchor, target: RailAnchor, free_start: bool, free_target: bool, voxel_m: f32) -> Option<(RailAnchor, RailAnchor)> {
    let radius = vi_machines::rail_geometry::CORNER_RADIUS_M / voxel_m;
    let forward = start.outward.try_normalize()?;
    let right = start.up.cross(forward).try_normalize()?;
    let headings: &[Vec3] = if free_start { &[forward, right, -right, -forward] } else { &[forward] };
    let mut best = None;
    for &heading in headings {
        let side = start.up.cross(heading).try_normalize()?;
        for sign in [1.0, -1.0] {
            let end = RailAnchor { position: start.position + (heading + side * sign) * radius, outward: -side * sign, up: start.up };
            // A socket fixes the exit heading as well as its position. Two
            // quarter-turns can reach the same point from a free start;
            // prefer the one whose exact poses pass the real path solver.
            if !free_target {
                let candidate = RailAnchor { outward: heading, ..start };
                if RailPath::between(candidate, target, RailMode::Corner, voxel_m).is_some() {
                    return Some((candidate, target));
                }
            }
            let error = end.position.distance_squared(target.position);
            if best.as_ref().is_none_or(|(old, _, _)| error < *old) { best = Some((error, heading, end)); }
        }
    }
    let (_, heading, end) = best?;
    start.outward = heading;
    Some((start, if free_target { end } else { target }))
}

fn ray_point(eye: Vec3, look: Vec3, point: Vec3, limit: f32, radius: f32) -> Option<f32> {
    let t = (point - eye).dot(look);
    (t >= 0.0 && t <= limit && (eye + look * t).distance(point) <= radius).then_some(t)
}

/// Select the closest connection to the reticle, respecting the nearest opaque surface.
/// A warehouse socket sits inside its own coarse model collider: allow that
/// *same* front face to be aimed through to its recessed connection plane.
pub(crate) fn endpoint(world: &VoxelWorld, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<RailEndpoint> {
    let look = look.try_normalize()?;
    let voxel_m = world.body().voxel_m();
    let reach = BUILD_REACH_M / voxel_m;
    let limit = hit.map_or(reach, |h| h.distance + 0.1 / voxel_m).min(reach);
    let radius = CONNECTION_SNAP_M / voxel_m;
    let hit_machine = hit.filter(|h| world.materials().is_machine(h.material))
        .and_then(|h| machines.target_machine(h.cell).map(|(id, _)| id));
    let mut best: Option<(f32, f32, RailEndpoint)> = None;
    let mut offer = |candidate: RailEndpoint, anchor: RailAnchor, recessed: bool| {
        let t = if recessed {
            // Evaluate the visible end face at its actual socket plane,
            // not the box face that lies about half a metre in front of it.
            let h = hit.expect("recessed offer has its own model hit");
            let facing = -look.dot(anchor.outward);
            let offset = (h.point - anchor.position).dot(anchor.outward);
            if facing <= 0.15 || offset < -0.02 / voxel_m || offset > 0.60 / voxel_m { return; }
            let t = h.distance + offset / facing;
            if t < 0.0 || t > reach { return; }
            t
        } else {
            let Some(t) = ray_point(eye, look, anchor.position, limit, radius) else { return; };
            t
        };
        let error = (eye + look * t).distance_squared(anchor.position);
        if error > radius * radius { return; }
        // Larger spheres can overlap. Aiming exactly at an endpoint must
        // beat another endpoint closer to the camera but off the reticle.
        if best.as_ref().is_none_or(|(e, d, _)| error < *e || (error == *e && t < *d)) {
            best = Some((error, t, candidate));
        }
    };
    for port in machines.rail_ports() {
        let recessed = hit_machine == Some(port.machine) && machines.placement_by_id(port.machine)
            .is_some_and(|p| p.kind == vi_machines::MachineKind::Container);
        offer(RailEndpoint::Port { machine: port.machine, kind: port.kind }, port.anchor, recessed);
    }
    for support in machines.rails().supports() {
        if support.section.is_some() { continue; }
        // Both support connections occupy the same point; choose the face toward the camera.
        let end = if support.anchor.outward.dot(look) <= 0.0 { 0 } else { 1 };
        let candidate = RailEndpoint::Support { id: support.id, end };
        if let Some(anchor) = machines.rail_endpoint_anchor(candidate) { offer(candidate, anchor, false); }
    }
    for section in machines.rails().sections() {
        for end in 0..2 {
            let candidate = RailEndpoint::Free { section: section.id, end };
            if let Some(anchor) = machines.rail_endpoint_anchor(candidate) { offer(candidate, anchor, false); }
        }
    }
    if let Some((_, _, candidate)) = best { return Some(candidate); }
    let hit = hit?;
    let up = world.up_at(hit.point);
    let outward = (look - up * look.dot(up)).try_normalize().unwrap_or_else(|| up.any_orthonormal_vector());
    Some(RailEndpoint::Ground { anchor: RailAnchor { position: hit.point + up * (AXIS_M / voxel_m), outward, up } })
}

pub fn section_hit(world: &VoxelWorld, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<(u32, f32, RailLane)> {
    let look = look.normalize_or_zero();
    let voxel_m = world.body().voxel_m();
    let limit = hit.map_or(BUILD_REACH_M / voxel_m, |h| h.distance + 0.1 / voxel_m);
    let mut best: Option<(f32, u32, f32, RailLane)> = None;
    for section in machines.rails().sections() {
        let samples = section.path.samples();
        let mut distance = 0.0;
        for (i, pose) in samples.iter().enumerate() {
            if i > 0 { distance += samples[i - 1].position.distance(pose.position) * voxel_m; }
            let point = pose.position - pose.rotation * Vec3::Y * (0.06 * RAIL_SCALE / voxel_m);
            if let Some(t) = ray_point(eye, look, point, limit, 0.14 * RAIL_SCALE / voxel_m) {
                let error = (eye + look * t).distance_squared(point);
                if best.as_ref().is_none_or(|(old, ..)| error < *old) {
                    best = Some((error, section.id, distance, RailLane::Lower));
                }
            }
        }
    }
    best.map(|(_, id, distance, lane)| (id, distance, lane))
}

pub fn depot_hit(world: &VoxelWorld, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<RailEndpoint> {
    let voxel_m = world.body().voxel_m();
    let limit = hit.map_or(3.0 / voxel_m, |h| h.distance + 0.1 / voxel_m).min(3.0 / voxel_m);
    let look = look.normalize_or_zero();
    machines.rail_ports().into_iter().filter(|port| port.connected).filter_map(|port| {
        let t = ray_point(eye, look, port.anchor.position, limit, SNAP_M / voxel_m)?;
        Some((t, RailEndpoint::Port { machine: port.machine, kind: port.kind }))
    }).min_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, endpoint)| endpoint)
}

pub fn aim_marker(tools: &Toolbelt, world: &VoxelWorld, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<(Vec3, bool)> {
    let Tool::Rail(kind) = tools.tool else { return None };
    let position = if kind == RailTool::Cart {
        let (id, distance, lane) = section_hit(world, machines, hit, eye, look)?;
        let section = machines.rails().sections().iter().find(|s| s.id == id)?;
        let pose = section.path.sample(distance);
        pose.position + pose.rotation * Vec3::Y * ((if lane == RailLane::Upper { 0.06 } else { -0.06 }) * RAIL_SCALE / world.body().voxel_m())
    } else {
        machines.rail_endpoint_anchor(endpoint(world, machines, hit, eye, look)?)?.position
    };
    let waiting_for_start = matches!(kind, RailTool::Track | RailTool::Corner) && tools.rail_start.is_none();
    let start_valid = if let Some(RailEndpoint::Port { machine, kind }) = endpoint(world, machines, hit, eye, look) {
        !machines.rail_ports().iter().any(|p| p.machine == machine && p.kind == kind && p.connected)
    } else { true };
    Some((position, if waiting_for_start { start_valid } else { preview(tools, world, machines, hit, eye, look).is_some() }))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RailRemoval { Object(u32), Turnaround(RailEndpoint), Cart(u32) }

pub fn removal_hit(world: &VoxelWorld, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<RailRemoval> {
    let voxel_m = world.body().voxel_m();
    let look = look.normalize_or_zero();
    let limit = hit.map_or(BUILD_REACH_M / voxel_m, |h| h.distance + 0.1 / voxel_m);
    let mut best: Option<(f32, RailRemoval)> = None;
    for cart in machines.rails().carts() {
        if matches!(cart.phase, vi_machines::rail::RailCartPhase::Parked { .. }) { continue; }
        if let Some(pose) = machines.rail_cart_pose(cart) {
            let center = pose.position + pose.rotation * Vec3::Y * (0.06 * RAIL_SCALE / voxel_m);
            if let Some(t) = ray_point(eye, look, center, limit, 0.4 / voxel_m) {
                if best.as_ref().is_none_or(|(old, _)| t < *old) { best = Some((t, RailRemoval::Cart(cart.id))); }
            }
        }
    }
    for (target, anchor) in machines.rails().supports().iter().map(|s| (RailRemoval::Object(s.section.unwrap_or(s.id)), Some(s.anchor)))
        .chain(machines.rails().turnarounds().iter().map(|&e| (RailRemoval::Turnaround(e), machines.rail_endpoint_anchor(e)))) {
        if let Some(anchor) = anchor {
            if let Some(t) = ray_point(eye, look, anchor.position, limit, SNAP_M / voxel_m) {
                if best.as_ref().is_none_or(|(old, _)| t < *old) { best = Some((t, target)); }
            }
        }
    }
    best.map(|(_, target)| target).or_else(|| section_hit(world, machines, hit, eye, look).map(|(id, _, _)| RailRemoval::Object(id)))
}

pub fn preview_result(tools: &Toolbelt, world: &VoxelWorld, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Result<RailPlan, vi_machines::rail::RailBuildError> {
    machines.rail_plan(world, preview_command(tools, world, machines, hit, eye, look)?)
}

/// A refused preview: the reason, plus the route it would have taken when there is one to show.
#[derive(Clone, Debug)]
pub struct RailBlocked {
    pub error: vi_machines::rail::RailBuildError,
    pub failure: Option<vi_machines::rail::RailFailure>,
}

/// Like [`preview_result`], but a refused section keeps its ghost route and the offending spot.
pub fn preview_blocked(tools: &Toolbelt, world: &VoxelWorld, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Result<RailPlan, RailBlocked> {
    let command = preview_command(tools, world, machines, hit, eye, look).map_err(|error| RailBlocked { error, failure: None })?;
    machines.rail_plan(world, command).map_err(|error| {
        let failure = machines.rail_failure(world, command);
        RailBlocked { error, failure }
    })
}

fn preview_command(tools: &Toolbelt, world: &VoxelWorld, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Result<RailBuild, vi_machines::rail::RailBuildError> {
    use vi_machines::rail::RailBuildError as E;
    let Tool::Rail(kind) = tools.tool else { return Err(E::InvalidEndpoint) };
    let command = match kind {
        RailTool::Track | RailTool::Corner => {
            let from = tools.rail_start.ok_or(E::InvalidEndpoint)?;
            let mut from = if kind == RailTool::Corner {
                rotate_ground(from, None, tools.adjust_degrees().x.to_radians())
            } else { from };
            let mode = if kind == RailTool::Corner { RailMode::Corner } else { tools.rail_mode };
            let aimed = endpoint(world, machines, hit, eye, look).ok_or(E::InvalidEndpoint)?;
            let to = if mode == RailMode::Corner {
                let a = machines.rail_endpoint_anchor(from).ok_or(E::InvalidEndpoint)?;
                let target = machines.rail_endpoint_anchor(aimed).ok_or(E::InvalidEndpoint)?;
                let (start, end) = corner_anchors(a, target,
                    matches!(from, RailEndpoint::Ground { .. }),
                    matches!(aimed, RailEndpoint::Ground { .. }),
                    world.body().voxel_m()).ok_or(E::InvalidGeometry)?;
                if matches!(from, RailEndpoint::Ground { .. }) { from = RailEndpoint::Ground { anchor: start }; }
                if matches!(aimed, RailEndpoint::Ground { .. }) { RailEndpoint::Ground { anchor: end } } else { aimed }
            } else {
                let aimed = if let RailEndpoint::Ground { mut anchor } = aimed {
                    let start = machines.rail_endpoint_anchor(from).ok_or(E::InvalidEndpoint)?;
                    if !matches!(from, RailEndpoint::Ground { .. }) {
                        let up = start.up.normalize_or_zero();
                        let delta = anchor.position - start.position;
                        let height = delta.dot(up);
                        let axis = (start.outward - up * start.outward.dot(up)).normalize_or_zero();
                        let horizontal = delta - up * height;
                        if axis != Vec3::ZERO && horizontal.normalize_or_zero().dot(axis) >= 6.0_f32.to_radians().cos() {
                            let level = if height.abs() * world.body().voxel_m() <= 0.25 { 0.0 } else { height };
                            anchor.position = start.position + axis * horizontal.dot(axis) + up * level;
                        }
                    }
                    anchor.outward = (start.position - anchor.position).try_normalize().ok_or(E::InvalidGeometry)?;
                    RailEndpoint::Ground { anchor }
                } else { aimed };
                rotate_ground(aimed, None, tools.adjust_degrees().x.to_radians())
            };
            RailBuild::Section { from, to, mode }
        }
        RailTool::Support => {
            let RailEndpoint::Ground { anchor } = endpoint(world, machines, hit, eye, look).ok_or(E::InvalidEndpoint)? else { return Err(E::InvalidEndpoint) };
            let mut anchor = anchor;
            let frame = crate::build_pose::heading_at(tools.pose.heading, anchor.up);
            anchor.outward = frame * crate::build::yaw_only(tools.adjust) * Vec3::Z;
            RailBuild::Support { anchor }
        }
        RailTool::Turnaround => RailBuild::Turnaround { port: endpoint(world, machines, hit, eye, look).ok_or(E::InvalidEndpoint)? },
        RailTool::Cart => {
            let (section, distance_m, lane) = section_hit(world, machines, hit, eye, look).ok_or(E::InvalidEndpoint)?;
            RailBuild::Cart { section, distance_m, lane }
        }
    };
    Ok(command)
}

pub fn preview(tools: &Toolbelt, world: &VoxelWorld, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3) -> Option<RailPlan> {
    preview_result(tools, world, machines, hit, eye, look).ok()
}

/// Decimal with a comma and no trailing zeros, rounded towards `round` (-1 down, 1 up, 0 nearest).
fn number(value: f32, decimals: i32, round: i32) -> String {
    let scale = 10f32.powi(decimals);
    let scaled = value * scale;
    let scaled = match round { r if r < 0 => (scaled + 1e-3).floor(), r if r > 0 => (scaled - 1e-3).ceil(), _ => scaled.round() };
    let text = format!("{:.*}", decimals as usize, scaled / scale);
    text.trim_end_matches('0').trim_end_matches('.').replace('.', ",")
}

/// Player-facing reason with the numbers that explain it: what the route has and what it needs.
pub fn fault_label(fault: vi_machines::rail_geometry::RailFault) -> String {
    use vi_machines::rail_geometry::RailFault::*;
    match fault {
        Curvature { radius_m, required_m } => format!("Слишком крутой поворот: радиус {} м, нужно {} м", number(radius_m, 2, -1), number(required_m, 2, 1)),
        Turn { degrees } => format!("Слишком резкий поворот: {}°, максимум 90°", number(degrees, 1, 1)),
        Length { length_m, max_m } => format!("Слишком длинный рельс: длина {} м, максимум {} м", number(length_m, 1, 1), number(max_m, 1, 0)),
        Shape => "Выходы соединений не стыкуются: выровняйте направления".into(),
    }
}

/// Text under the crosshair for a refused preview.
pub fn blocked_label(blocked: &RailBlocked) -> String {
    match blocked.failure.as_ref().and_then(|f| f.diagnosis.violation) {
        Some(violation) => fault_label(violation.fault),
        None => error_label(blocked.error).into(),
    }
}

pub fn error_label(error: vi_machines::rail::RailBuildError) -> &'static str {
    use vi_machines::rail::RailBuildError::*;
    match error {
        InvalidEndpoint => "Выберите подходящее соединение или поверхность",
        Occupied => "Соединение уже занято",
        InvalidGeometry => "Недопустимая длина, уклон или форма пути",
        Collision => "Путь или опора пересекает препятствие",
        StalePlan => "Мир изменился; повторите попытку",
        IncompleteLine => "Замкните рельсы в кольцо или соедините выход со входом",
        DepotFull => "В депо нет свободного места",
        CartLimit => "На линии достигнут предел вагонеток",
        TooClose => "Другая вагонетка находится слишком близко",
        InUse => "Сначала разгрузите вагонетки или отсоедините секции от опоры",
        NotFound => "Объект больше не существует",
    }
}

pub fn apply(tools: &mut Toolbelt, world: &mut VoxelWorld, machines: &mut MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3, input: ToolInput, kind: RailTool) {
    if input.secondary_pressed { tools.rail_start = None; tools.message = Some("Строительство отменено".into()); return; }
    if !input.primary_pressed { return; }
    if matches!(kind, RailTool::Track | RailTool::Corner) && tools.rail_start.is_none() {
        let start = endpoint(world, machines, hit, eye, look);
        if let Some(RailEndpoint::Port { machine, kind }) = start {
            if machines.rail_ports().iter().any(|p| p.machine == machine && p.kind == kind && p.connected) {
                tools.message = Some(error_label(vi_machines::rail::RailBuildError::Occupied).into());
                return;
            }
        }
        tools.rail_start = start;
        tools.message = Some(if tools.rail_start.is_some() { "Начало выбрано: укажите конец; ПКМ — отмена" } else { "Наведите на поверхность или свободное соединение" }.into());
        return;
    }
    let plan = match preview_blocked(tools, world, machines, hit, eye, look) {
        Ok(plan) => plan,
        Err(blocked) => { tools.message = Some(blocked_label(&blocked)); return; }
    };
    match machines.rail_commit(world, plan) {
        Ok(()) => { tools.rail_start = None; tools.message = Some("Построено".into()); }
        Err(error) => tools.message = Some(error_label(error).into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_rail_support_keeps_selected_heading_but_respects_manual_yaw() {
        use glam::IVec3;
        let world = vi_world::test_util::small_world(96);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let point = world.center() + Vec3::Y * (world.radius() + 8.0);
        let hit = RayHit { cell: point.floor().as_ivec3(), normal: IVec3::Y, point,
            distance: 20.0, material: world.materials().require("regolith").unwrap() };
        let mut tools = Toolbelt::new();
        tools.select(Tool::Rail(RailTool::Support));
        tools.capture_build_heading(Vec3::Y, Vec3::X);
        let preview = |tools: &Toolbelt, look: Vec3| {
            let eye = point - look * 20.0;
            let RailBuild::Support { anchor } = preview_command(tools, &world, &machines, Some(&hit), eye, look).unwrap() else { panic!("expected a support") };
            anchor
        };
        let a = preview(&tools, Vec3::new(0.3, -1.0, 0.0).normalize());
        let b = preview(&tools, Vec3::new(0.0, -1.0, -0.3).normalize());
        assert_eq!(a.position, b.position);
        assert!(a.outward.dot(b.outward) > 0.99999);
        tools.rotate(vi_machines::RotateAxis::Yaw, 1.0, false, false);
        let turned = preview(&tools, Vec3::NEG_Y);
        let expected = glam::Quat::from_axis_angle(a.up, tools.adjust_degrees().x.to_radians()) * a.outward;
        assert!(turned.outward.dot(expected) > 0.99999);
        assert!(turned.outward.dot(a.outward) < 0.9999);
    }

    #[test]
    fn rail_tool_clicks_cancel_build_and_reject_obstacle() {
        use glam::IVec3;
        use vi_core::AIR;
        use vi_world::test_util::small_world;

        let mut world = small_world(256);
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let rock = world.materials().require("anorthosite").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().radius() + 80.0)).floor().as_ivec3();
        // A small, explicit flat patch leaves the path and the entire cart envelope in air.
        for x in -10..=60 { for z in -10..=35 {
            world.set(base + IVec3::new(x, -1, z), rock);
            for y in 0..=12 { world.set(base + IVec3::new(x, y, z), AIR); }
        } }
        let point = |x: i32, z: i32| (base + IVec3::new(x, 0, z)).as_vec3() + Vec3::new(0.5, 0.0, 0.5);
        let aim = |point: Vec3| {
            let look = Vec3::new(0.2, -1.0, 0.0).normalize();
            let eye = point - look * 20.0;
            let hit = RayHit { cell: (point - Vec3::Y * 0.1).floor().as_ivec3(), normal: IVec3::Y, distance: 20.0, point, material: rock };
            (hit, eye, look)
        };
        let click = ToolInput { primary: true, primary_pressed: true, ..Default::default() };
        let cancel = ToolInput { secondary_pressed: true, ..Default::default() };
        let mut tools = Toolbelt::new();
        tools.select(Tool::Rail(RailTool::Track));
        assert_eq!(tools.tool, Tool::Rail(RailTool::Track));
        let (a, eye_a, look_a) = aim(point(0, 0));
        let (b, eye_b, look_b) = aim(point(40, 0));
        tools.apply(&mut world, &mut machines, Some(a), eye_a, look_a, click, 1.0 / 30.0);
        assert!(tools.rail_start.is_some());
        assert!(machines.rails().sections().is_empty());
        tools.apply(&mut world, &mut machines, Some(a), eye_a, look_a, cancel, 1.0 / 30.0);
        assert!(tools.rail_start.is_none());
        tools.apply(&mut world, &mut machines, Some(a), eye_a, look_a, click, 1.0 / 30.0);
        tools.apply(&mut world, &mut machines, Some(b), eye_b, look_b, click, 1.0 / 30.0);
        assert_eq!(machines.rails().sections().len(), 1, "{:?}", tools.message);
        assert!(machines.rails().carts().is_empty());
        assert!(tools.rail_start.is_none());

        let owner = machines.rails().sections()[0].id;
        let support = machines.rails().supports().iter().find(|p| p.section == Some(owner)).unwrap();
        let above = support.anchor.position + Vec3::Y * 20.0;
        assert_eq!(removal_hit(&world, &machines, None, above, -Vec3::Y), Some(RailRemoval::Object(owner)));

        let (c, eye_c, look_c) = aim(point(0, 20));
        let (d, eye_d, look_d) = aim(point(40, 20));
        for y in 1..=12 { world.set(base + IVec3::new(20, y, 20), rock); }
        tools.apply(&mut world, &mut machines, Some(c), eye_c, look_c, click, 1.0 / 30.0);
        tools.apply(&mut world, &mut machines, Some(d), eye_d, look_d, click, 1.0 / 30.0);
        assert_eq!(machines.rails().sections().len(), 1, "obstacle must prevent a second section");
        assert_eq!(tools.message.as_deref(), Some(error_label(vi_machines::rail::RailBuildError::Collision)));
    }

    #[test]
    fn fault_labels_show_have_and_need_numbers() {
        use vi_machines::rail_geometry::RailFault::*;
        assert!(fault_label(Curvature { radius_m: 0.2, required_m: 0.34 }).contains("радиус 0,2 м, нужно 0,34 м"));
        assert!(fault_label(Turn { degrees: 100.0 }).contains("100°, максимум 90°"));
        assert!(fault_label(Length { length_m: 23.0, max_m: 20.0 }).contains("длина 23 м, максимум 20 м"));
        // Rounding never makes a refused value look equal to its limit.
        assert!(fault_label(Turn { degrees: 90.04 }).contains("90,1°, максимум 90°"));
        assert!(fault_label(Curvature { radius_m: 0.2269, required_m: 0.226_932_1 }).contains("нужно 0,23 м"));
    }

    #[test]
    fn track_preview_accepts_steep_routes_and_reports_terrain_collisions() {
        use glam::IVec3;
        use vi_core::AIR;
        use vi_world::test_util::small_world;

        let mut world = small_world(256);
        let machines = MachineSystem::new(world.materials()).unwrap();
        let rock = world.materials().require("anorthosite").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().radius() + 80.0)).floor().as_ivec3();
        for x in -10..=60 { for z in -10..=35 {
            world.set(base + IVec3::new(x, -1, z), rock);
            for y in 0..=40 { world.set(base + IVec3::new(x, y, z), AIR); }
        } }
        let point = |x: i32, y: i32, z: i32| (base + IVec3::new(x, y, z)).as_vec3() + Vec3::new(0.5, 0.0, 0.5);
        let aim = |point: Vec3| {
            let look = Vec3::new(0.2, -1.0, 0.0).normalize();
            let eye = point - look * 20.0;
            let hit = RayHit { cell: (point - Vec3::Y * 0.1).floor().as_ivec3(), normal: IVec3::Y, distance: 20.0, point, material: rock };
            (hit, eye, look)
        };
        let mut tools = Toolbelt::new();
        tools.select(Tool::Rail(RailTool::Track));
        let (a, ..) = aim(point(0, 0, 0));
        tools.rail_start = endpoint(&world, &machines, Some(&a), Vec3::ZERO, Vec3::Y);
        let start = tools.rail_start.is_some();
        let (ok, eye, look) = aim(point(40, 0, 0));
        let (steep, eye_s, look_s) = aim(point(40, 40, 0));
        if !start {
            tools.rail_start = endpoint(&world, &machines, Some(&a), a.point + Vec3::Y * 20.0, -Vec3::Y);
        }
        assert!(tools.rail_start.is_some());

        let plan = preview_blocked(&tools, &world, &machines, Some(&ok), eye, look);
        assert!(plan.as_ref().is_ok_and(|p| p.path.is_some()), "valid target keeps the plan: {:?}", plan.err());

        let plan = preview_blocked(&tools, &world, &machines, Some(&steep), eye_s, look_s);
        assert!(plan.as_ref().is_ok_and(|p| p.path.is_some()), "steep route: {:?}", plan.err());

        let cell = (point(20, 20, 0) + Vec3::Y * (AXIS_M / world.body().voxel_m())).floor().as_ivec3();
        world.set(cell, rock);
        let blocked = preview_blocked(&tools, &world, &machines, Some(&steep), eye_s, look_s).expect_err("terrain collision");
        assert_eq!(blocked.error, vi_machines::rail::RailBuildError::Collision);
        let failure = blocked.failure.expect("ghost route");
        assert!(failure.diagnosis.path.is_some());
        assert!(failure.blocked_at.is_some());
    }

    #[test]
    fn rail_mode_key_cycles_two_modes_and_corner_is_a_separate_tool() {
        let mut tools = Toolbelt::new();
        tools.select(Tool::Rail(RailTool::Track));
        assert_eq!(tools.rail_mode, RailMode::Auto);
        assert!(tools.toggle_build_mode());
        assert_eq!(tools.rail_mode, RailMode::Straight);
        assert!(tools.toggle_build_mode());
        assert_eq!(tools.rail_mode, RailMode::Auto);
        tools.select(Tool::Rail(RailTool::Corner));
        assert!(!tools.toggle_build_mode());
        assert_eq!(tools.rail_mode, RailMode::Auto);
    }

    #[test]
    fn wheel_rotates_free_track_at_aim_and_keeps_sockets_fixed() {
        let start = Vec3::X * 5.0;
        let end = RailEndpoint::Ground { anchor: RailAnchor { position: start + Vec3::Z * 40.0, outward: Vec3::Z, up: Vec3::Y } };
        let RailEndpoint::Ground { anchor } = rotate_ground(end, None, std::f32::consts::FRAC_PI_2) else { panic!() };
        assert!(anchor.position.abs_diff_eq(start + 40.0 * Vec3::Z, 1e-4));
        let socket = RailEndpoint::Support { id: 1, end: 0 };
        assert_eq!(rotate_ground(socket, Some(start), 0.5), socket);
    }

    #[test]
    fn corner_selects_both_sides_and_preserves_fixed_heading() {
        let start = RailAnchor { position: Vec3::ZERO, outward: Vec3::Z, up: Vec3::Y };
        for sign in [-1.0, 1.0] {
            let target = Vec3::Z * 10.0 + Vec3::X * (10.0 * sign);
            for free in [false, true] {
                let target_anchor = RailAnchor { position: target, ..start };
                let (a, b) = corner_anchors(start, target_anchor, free, true, vi_machines::rail_geometry::CORNER_RADIUS_M / 10.0).unwrap();
                assert!(a.outward.abs_diff_eq(Vec3::Z, 1e-5));
                assert!(b.position.abs_diff_eq(target, 1e-5));
                assert!(b.outward.abs_diff_eq(-Vec3::X * sign, 1e-5));
            }
        }
        let target = RailAnchor { position: Vec3::X * 10.0 - Vec3::Z * 10.0, ..start };
        let (a, b) = corner_anchors(start, target, true, true, vi_machines::rail_geometry::CORNER_RADIUS_M / 10.0).unwrap();
        assert!(b.position.abs_diff_eq(Vec3::X * 10.0 - Vec3::Z * 10.0, 1e-5));
        assert!(a.outward != Vec3::Z);
    }

    #[test]
    fn free_start_corner_respects_fixed_destination_heading() {
        let voxel_m = vi_core::units::WORLD_VOXEL_SIZE_M;
        let radius = vi_machines::rail_geometry::CORNER_RADIUS_M / voxel_m;
        let start = RailAnchor { position: Vec3::ZERO, outward: Vec3::Z, up: Vec3::Y };
        for x in [-1.0, 1.0] {
            for z in [-1.0, 1.0] {
                for (start_heading, exit_heading) in [(Vec3::X * x, -Vec3::Z * z), (Vec3::Z * z, -Vec3::X * x)] {
                    let target = RailAnchor { position: (Vec3::X * x + Vec3::Z * z) * radius, outward: exit_heading, up: Vec3::Y };
                    let (a, b) = corner_anchors(start, target, true, false, voxel_m).unwrap();
                    assert!(a.outward.abs_diff_eq(start_heading, 1e-5), "{a:?} -> {b:?}");
                    assert_eq!(b, target);
                    assert!(RailPath::between(a, b, RailMode::Corner, voxel_m).is_some());
                }
            }
        }
        // A socket cannot move or rotate merely to make an invalid corner fit.
        let bad = RailAnchor { position: Vec3::X * radius * 2.0, outward: -Vec3::Z, up: Vec3::Y };
        let (a, b) = corner_anchors(start, bad, true, false, voxel_m).unwrap();
        assert_eq!(b, bad);
        assert!(RailPath::between(a, b, RailMode::Corner, voxel_m).is_none());
    }

    #[test]
    fn fixed_support_corner_preview_accepts_both_turns() {
        use glam::IVec3;
        use vi_core::AIR;
        use vi_world::test_util::small_world;

        let mut world = small_world(256);
        let rock = world.materials().require("anorthosite").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().radius() + 80.0)).floor().as_ivec3();
        for x in -50..=50 { for z in -20..=60 {
            world.set(base + IVec3::new(x, -1, z), rock);
            for y in 0..=12 { world.set(base + IVec3::new(x, y, z), AIR); }
        } }
        let point = base.as_vec3() + Vec3::new(0.5, 0.0, 0.5);
        let up = world.up_at(point);
        let start = RailAnchor { position: point + up * (AXIS_M / world.body().voxel_m()), outward: Vec3::Z, up };
        let radius = vi_machines::rail_geometry::CORNER_RADIUS_M / world.body().voxel_m();
        for sign in [-1.0, 1.0] {
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let plan = machines.rail_plan(&world, RailBuild::Support { anchor: start }).unwrap();
            machines.rail_commit(&world, plan).unwrap();
            let id = machines.rails().supports()[0].id;
            let mut tools = Toolbelt::new();
            tools.select(Tool::Rail(RailTool::Corner));
            tools.rail_start = Some(RailEndpoint::Support { id, end: 0 });
            let heading = machines.rail_endpoint_anchor(tools.rail_start.unwrap()).unwrap().outward;
            let target = point + (heading + up.cross(heading) * sign) * (radius * 3.0);
            let look = Vec3::new(0.2, -1.0, 0.0).normalize();
            let eye = target - look * 20.0;
            let hit = RayHit { cell: (target - up * 0.1).floor().as_ivec3(), normal: IVec3::Y, distance: 20.0, point: target, material: rock };
            let result = preview_result(&tools, &world, &machines, Some(&hit), eye, look);
            assert!(result.is_ok(), "turn {sign}: {:?}", result.err());
        }
    }

    #[test]
    fn warehouse_connection_selects_recessed_port_not_its_own_collider() {
        use glam::Quat;
        use vi_machines::{MachineKind, Placement, PortKind};
        use vi_world::test_util::small_world;

        for rotation in [Quat::IDENTITY, Quat::from_rotation_y(0.65) * Quat::from_rotation_z(0.22)] {
            let mut world = small_world(256);
            let mut machines = MachineSystem::new(world.materials()).unwrap();
            let origin = world.center() + Vec3::Y * (world.generator().radius() + 80.0);
            let machine = machines.place(&mut world, Placement::new(MachineKind::Container, origin, rotation)).unwrap();
            for kind in [PortKind::Input, PortKind::Output] {
                let expected = RailEndpoint::Port { machine, kind };
                let anchor = machines.rail_endpoint_anchor(expected).unwrap();
                let voxel = world.body().voxel_m();
                let look = -anchor.outward;
                let right = anchor.up.cross(anchor.outward);
                for offset_m in [0.0, 0.94, -0.94] {
                    let eye = anchor.position + anchor.outward * (3.0/voxel) + right * (offset_m/voxel);
                    let hit = machines.raycast_model(eye, look, 6.0/voxel).expect("hits the outer box");
                    assert_eq!(machines.target_machine(hit.cell).map(|p| p.0), Some(machine));
                    assert!(hit.distance < 2.9/voxel, "outer box stops the old aim before the recess");
                    assert_eq!(endpoint(&world, &machines, Some(&hit), eye, look), Some(expected), "{rotation:?}, {kind:?}, offset={offset_m}");
                }
                // A genuine rock wall in front of this same socket must still block it.
                let eye = anchor.position + anchor.outward * (3.0/voxel);
                let rock = world.materials().require("anorthosite").unwrap();
                let cell = (eye + look * (1.0/voxel)).floor().as_ivec3();
                assert!(world.set(cell, rock));
                let hit = vi_world::raycast(&world, eye, look, 6.0/voxel).expect("terrain occludes port");
                assert_eq!(hit.material, rock);
                assert!(!matches!(endpoint(&world, &machines, Some(&hit), eye, look), Some(RailEndpoint::Port { .. })));
                assert!(world.set(cell, vi_core::AIR));
            }
        }
    }

    #[test]
    fn port_aim_respects_occlusion_and_snap_radius() {
        let eye = Vec3::ZERO;
        let ray = Vec3::Z;
        assert!(ray_point(eye, ray, Vec3::new(0.2, 0.0, 3.0), 4.0, 0.3).is_some());
        assert!(ray_point(eye, ray, Vec3::new(0.2, 0.0, 3.0), 2.0, 0.3).is_none());
        assert!(ray_point(eye, ray, Vec3::new(0.4, 0.0, 3.0), 4.0, 0.3).is_none());
        assert!(ray_point(eye, ray, -Vec3::Z, 4.0, 0.3).is_none());
    }
}
