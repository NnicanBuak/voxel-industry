//! Numeric tests of the monorail: delivery, capacity, depots, limits and removal rules.
use glam::{IVec3, Quat, Vec3};
use vi_core::MaterialId;
use vi_world::test_util::small_world;
use vi_world::VoxelWorld;

use crate::rail::{RailBuild, RailBuildError, RailCartPhase, RailEndpoint, RailLane, RailWait, CART_CAPACITY, DEPOT_CAPACITY};
use crate::rail_geometry::RailMode;
use crate::tests::{ground_point, level_ground, system, vox};
use crate::*;

struct Line {
    world: VoxelWorld,
    machines: MachineSystem,
    a: u32,
    b: u32,
    section: u32,
    regolith: MaterialId,
    cells: [(u32, IVec3); 2],
}

/// Two containers on flat ground facing each other, joined by one straight section.
fn line() -> Line { line_with_length(6.0) }

fn line_with_length(length: f32) -> Line {
    let mut world = small_world(128);
    let regolith = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    let centre = ground_point(&world, IVec3::ZERO);
    level_ground(&mut world, centre, 30.0, centre.y);
    let origin = centre + Vec3::Y * vox(1.0);
    let spacing_m = 4.086 + length;
    let sink_origin = origin + Vec3::Z * vox(spacing_m);
    let a = machines.place(&mut world, Placement::new(MachineKind::Container, origin, Quat::IDENTITY)).unwrap();
    let b = machines.place(&mut world, Placement::new(MachineKind::Container, sink_origin, Quat::IDENTITY)).unwrap();
    let from = RailEndpoint::Port { machine: a, kind: PortKind::Output };
    let to = RailEndpoint::Port { machine: b, kind: PortKind::Input };
    let plan = machines.rail_plan(&world, RailBuild::Section { from, to, mode: RailMode::Straight }).expect("section plan");
    machines.rail_commit(&world, plan).expect("section commit");
    let section = machines.rails().sections()[0].id;
    let cell = |p: Vec3| (p + Vec3::Y * vox(1.0)).floor().as_ivec3();
    let cells = [(a, cell(origin)), (b, cell(sink_origin))];
    Line { world, machines, a, b, section, regolith, cells }
}

impl Line {
    fn place_cart(&mut self, lane: RailLane, distance_m: f32) -> Result<(), RailBuildError> {
        let plan = self.machines.rail_plan(&self.world, RailBuild::Cart { section: self.section, distance_m, lane })?;
        self.machines.rail_commit(&self.world, plan)
    }
    fn tick(&mut self, n: usize) {
        for _ in 0..n { self.machines.tick(&mut self.world); }
    }
    fn stock(&self, id: u32) -> u32 {
        let cell = self.cell(id);
        self.machines.inventory_at(cell).map(|i| i.input.values().sum()).unwrap_or(0)
    }
    fn cell(&self, id: u32) -> IVec3 {
        self.cells.iter().find(|(machine, _)| *machine == id).unwrap().1
    }
    fn in_carts(&self) -> u32 {
        self.machines.rails().carts().iter().map(|c| c.cargo.values().sum::<u32>()).sum()
    }
    fn mass(&self) -> f64 {
        let materials = self.world.materials();
        let carts = self.machines.rails().carts().iter().flat_map(|c| c.cargo.iter().map(|(&m, &n)| (m, n)));
        let stored = [self.a, self.b].into_iter().filter_map(|id| self.machines.inventory_at(self.cell(id))).flat_map(|i| i.input.into_iter());
        carts.chain(stored).map(|(m, n)| materials.get(m).density as f64 * n as f64).sum()
    }
}

#[test]
fn closed_ring_carts_keep_circulating_after_restore() {
    use crate::rail::{RailSystem, CART_SPACING_M};
    use crate::rail_geometry::{RailAnchor, CORNER_RADIUS_M};

    for lane in [RailLane::Upper, RailLane::Lower] {
        let mut world = small_world(128);
        let mut machines = system(&world);
        let centre = ground_point(&world, IVec3::ZERO);
        level_ground(&mut world, centre, 30.0, centre.y);
        let centre = centre + Vec3::Y * vox(2.0);
        let radius = vox(CORNER_RADIUS_M);
        let anchors = [(-Vec3::X, Vec3::Z), (Vec3::Z, Vec3::X), (Vec3::X, -Vec3::Z), (-Vec3::Z, -Vec3::X)];
        let ground = |index: usize, sign: f32| RailEndpoint::Ground {
            anchor: RailAnchor {
                position: centre + anchors[index].0 * radius,
                outward: anchors[index].1 * sign,
                up: Vec3::Y,
            },
        };
        let mut first = 0;
        let mut last = 0;
        for index in 0..4 {
            let from = if index == 0 { ground(0, 1.0) } else { RailEndpoint::Free { section: last, end: 1 } };
            let to = if index == 3 { RailEndpoint::Free { section: first, end: 0 } } else { ground(index + 1, -1.0) };
            let plan = machines.rail_plan(&world, RailBuild::Section { from, to, mode: RailMode::Corner }).unwrap();
            machines.rail_commit(&world, plan).unwrap();
            last = machines.rails().sections().last().unwrap().id;
            if index == 0 { first = last; }
        }

        let route = machines.rails().route(first).unwrap();
        assert_eq!(route.len(), 4);
        assert_eq!(machines.rails().route(last).unwrap(), route);
        let lengths = machines.rails().section_lengths(&route);
        let total: f32 = lengths.iter().sum();
        let cart = |section, distance_m| RailBuild::Cart { section, distance_m, lane };
        let plan = machines.rail_plan(&world, cart(first, 0.0)).unwrap();
        machines.rail_commit(&world, plan).unwrap();
        assert!(matches!(machines.rail_plan(&world, cart(last, lengths[3])), Err(RailBuildError::TooClose)));
        let plan = machines.rail_plan(&world, cart(route[2].0, 0.0)).unwrap();
        machines.rail_commit(&world, plan).unwrap();
        machines.restore_rails(machines.rails_save()).unwrap();

        let positions = |machines: &MachineSystem| {
            let carts = machines.rails().carts();
            assert_eq!(carts.len(), 2);
            assert!(carts.iter().all(|cart| cart.phase == RailCartPhase::Travelling
                && cart.lane == lane && cart.cargo.is_empty() && machines.rail_cart_pose(cart).is_some()));
            std::array::from_fn::<_, 2, _>(|i| RailSystem::route_position(&route, &lengths, &carts[i]).unwrap())
        };
        let mut previous = positions(&machines);
        let mut travelled = [0.0; 2];
        let direction = if lane == RailLane::Upper { 1.0 } else { -1.0 };
        for _ in 0..600 {
            machines.tick(&mut world);
            let current = positions(&machines);
            let gap = (current[0] - current[1]).abs();
            assert!(gap.min(total - gap) >= CART_SPACING_M - 1e-4);
            for i in 0..2 {
                let advance = ((current[i] - previous[i]) * direction).rem_euclid(total);
                assert!(advance > 0.0 && advance < total * 0.25);
                travelled[i] += advance;
            }
            previous = current;
        }
        assert!(travelled.iter().all(|&distance| distance > 2.0 * total));
    }
}

#[test]
fn empty_line_has_no_carts_until_placed_by_hand() {
    let mut l = line();
    let materials = l.world.materials().clone();
    l.machines.inventory_add(l.a, l.regolith, 30, &materials);
    l.tick(600);
    assert!(l.machines.rails().carts().is_empty());
    assert_eq!(l.stock(l.a), 30);
}

#[test]
fn container_to_container_conserves_count_and_mass() {
    let mut l = line();
    let materials = l.world.materials().clone();
    assert_eq!(l.machines.inventory_add(l.a, l.regolith, 50, &materials), 50);
    let mass_before = l.mass();
    l.place_cart(RailLane::Lower, 0.0).unwrap();
    let mut max_in_cart = 0;
    for _ in 0..3000 {
        l.tick(1);
        max_in_cart = max_in_cart.max(l.in_carts());
        assert_eq!(l.stock(l.a) + l.in_carts() + l.stock(l.b), 50, "voxels never appear or vanish");
        assert!((l.mass() - mass_before).abs() < 1e-6);
        if l.stock(l.b) == 50 { break; }
    }
    assert_eq!(l.stock(l.b), 50);
    assert_eq!(l.stock(l.a), 0);
    assert!(max_in_cart > 0 && max_in_cart <= CART_CAPACITY);
}

#[test]
fn cart_carries_at_most_its_capacity() {
    let mut l = line();
    let materials = l.world.materials().clone();
    l.machines.inventory_add(l.a, l.regolith, 150, &materials);
    l.place_cart(RailLane::Lower, 0.0).unwrap();
    for _ in 0..4000 {
        l.tick(1);
        assert!(l.in_carts() <= CART_CAPACITY);
        assert_eq!(l.stock(l.a) + l.in_carts() + l.stock(l.b), 150);
    }
    assert_eq!(l.stock(l.b), 150, "one cart delivers three loads");
}

#[test]
fn full_receiver_keeps_the_rest_in_the_cart_until_space_frees() {
    let mut l = line();
    let materials = l.world.materials().clone();
    let filler = l.machines.inventory_add(l.b, l.regolith, 20_000, &materials);
    assert_eq!(filler, 20_000);
    l.machines.inventory_add(l.a, l.regolith, 40, &materials);
    l.place_cart(RailLane::Lower, 0.0).unwrap();
    l.tick(1500);
    assert_eq!(l.stock(l.b), 20_000);
    assert_eq!(l.in_carts(), 40, "cargo waits in the cart at B");
    let cart = l.machines.rails().carts()[0].clone();
    assert_eq!(l.machines.rail_cart_wait(&cart), Some(RailWait::ReceiverFull));
    assert_eq!(l.machines.remove_rail_cart(cart.id), Err(RailBuildError::InUse), "loaded cart is not removable");
    assert_eq!(l.machines.inventory_take(l.b, l.regolith, 25), 25);
    l.tick(300);
    assert_eq!(l.in_carts(), 15, "only freed room is unloaded");
    assert_eq!(l.machines.inventory_take(l.b, l.regolith, 100), 100);
    l.tick(600);
    assert_eq!(l.in_carts(), 0);
    assert_eq!(l.stock(l.b), 20_000 - 125 + 40);
}

#[test]
fn several_carts_run_in_both_directions_without_loss() {
    let mut l = line();
    let materials = l.world.materials().clone();
    l.machines.inventory_add(l.a, l.regolith, 400, &materials);
    for d in [0.0, 2.0, 4.0] { l.place_cart(RailLane::Lower, d).unwrap(); }
    let mut upper_seen = false;
    let mut lower_seen = false;
    for _ in 0..6000 {
        l.tick(1);
        for c in l.machines.rails().carts() {
            if matches!(c.phase, RailCartPhase::Travelling) {
                upper_seen |= c.lane == RailLane::Upper;
                lower_seen |= c.lane == RailLane::Lower;
            }
        }
        assert_eq!(l.stock(l.a) + l.in_carts() + l.stock(l.b), 400);
    }
    assert!(upper_seen && lower_seen, "carts travel on both sides");
    assert_eq!(l.stock(l.b), 400);
}

#[test]
fn opposing_cart_is_rejected_on_occupied_track() {
    let mut l = line();
    l.place_cart(RailLane::Lower, 0.0).unwrap();
    assert_eq!(l.place_cart(RailLane::Upper, 3.0), Err(RailBuildError::Occupied));
}

#[test]
fn old_container_socket_heights_and_cart_cargo_survive_restore() {
    use crate::rail_geometry::{RailPath, PORT_AXIS_M};
    let mut l = line();
    l.place_cart(RailLane::Lower, 0.0).unwrap();
    let mut legacy = l.machines.rails().clone();
    let section = &mut legacy.sections[0];
    let from = section.from;
    let to = section.to;
    let origin_a = l.machines.placement_by_id(l.a).unwrap().origin;
    let origin_b = l.machines.placement_by_id(l.b).unwrap().origin;
    let voxel = l.world.body().voxel_m();
    section.anchors.0.position.y = origin_a.y + PORT_AXIS_M / voxel;
    section.anchors.1.position.y = origin_b.y + PORT_AXIS_M / voxel;
    section.path = RailPath::between(section.anchors.0, section.anchors.1, section.mode, voxel).unwrap();
    let old = section.anchors;
    legacy.carts[0].cargo.insert(l.regolith,17);
    l.machines.restore_rails(legacy.save()).unwrap();
    assert_eq!(l.machines.rail_endpoint_anchor(from),Some(old.0));
    assert_eq!(l.machines.rail_endpoint_anchor(to),Some(old.1));
    assert_eq!(l.in_carts(),17);
}

#[test]
fn legacy_rail_saves_resume_without_opposing_traffic_or_cargo_loss() {
    use RailCartPhase::{Entering, Travelling, Turnaround};

    for phase in [Travelling, Entering { progress_m: 0.1 }, Turnaround { progress_m: 0.1 }] {
        let mut l = line();
        let materials = l.world.materials().clone();
        assert_eq!(l.machines.inventory_add(l.a, l.regolith, 13, &materials), 13);
        l.place_cart(RailLane::Lower, 0.0).unwrap();
        l.place_cart(RailLane::Lower, 3.0).unwrap();
        let mut legacy = l.machines.rails().clone();
        let end = legacy.sections()[0].path.len_m();
        legacy.carts[0].phase = phase;
        legacy.carts[0].distance_m = if phase == Travelling { 1.0 } else { 0.0 };
        legacy.carts[1].phase = phase;
        legacy.carts[1].lane = RailLane::Upper;
        legacy.carts[1].distance_m = if phase == Travelling { 3.0 } else { end };
        legacy.carts[1].cargo.insert(l.regolith, 17);
        let saved = ron::to_string(&legacy.save()).unwrap();
        l.machines.restore_rails(ron::from_str(&saved).unwrap()).unwrap();

        for _ in 0..1200 {
            l.tick(1);
            let carts = l.machines.rails().carts();
            assert!(!carts.iter().any(|a| a.phase == Travelling
                && carts.iter().any(|b| b.phase == Travelling && a.lane != b.lane)));
            assert_eq!(l.stock(l.a) + l.in_carts() + l.stock(l.b), 30, "{phase:?}");
            if l.stock(l.b) == 30 { break; }
        }
        assert_eq!(l.stock(l.b), 30, "{phase:?}");
    }
}

#[test]
fn loaded_cart_waits_for_opposing_traffic_to_clear() {
    let mut l = line();
    l.place_cart(RailLane::Lower, 0.0).unwrap();
    l.place_cart(RailLane::Lower, 3.0).unwrap();
    let mut rails = l.machines.rails().clone();
    rails.carts[0].phase = RailCartPhase::Parked { slot: 0 };
    rails.carts[0].cargo.insert(l.regolith, 10);
    l.machines.restore_rails(rails.save()).unwrap();

    let cart = l.machines.rails().carts()[0].clone();
    assert_eq!(l.machines.rail_cart_wait(&cart), Some(RailWait::TrackBusy));
    l.tick(1);
    assert_eq!(l.machines.rails().carts()[0].phase, cart.phase);
    l.tick(900);
    assert_eq!(l.stock(l.b), 10);
}

#[test]
fn depot_add_and_take_share_the_line_cap_and_preserve_cargo() {
    use crate::rail::{RailCartPhase::Parked, LINE_CART_CAPACITY};
    let mut l = line();
    let source = RailEndpoint::Port { machine: l.a, kind: PortKind::Output };
    let sink = RailEndpoint::Port { machine: l.b, kind: PortKind::Input };
    let status = l.machines.rail_depot_status(source).unwrap();
    assert!(status.complete_line && status.line_count==0 && status.line_capacity==7);
    for _ in 0..4 { l.machines.add_rail_depot_cart(source).unwrap(); }
    for _ in 0..3 { l.machines.add_rail_depot_cart(sink).unwrap(); }
    for endpoint in [source, sink] {
        let status=l.machines.rail_depot_status(endpoint).unwrap();
        assert_eq!(status.line_count, LINE_CART_CAPACITY);
        assert_eq!(l.machines.add_rail_depot_cart(endpoint), Err(RailBuildError::CartLimit));
    }
    assert!(l.machines.rails().carts().iter().all(|c|matches!(c.phase,Parked{..})&&c.cargo.is_empty()));
    let source_carts=l.machines.rail_depot_carts(source);
    assert_eq!(source_carts.len(),4); assert_eq!(l.machines.rail_depot_carts(sink).len(),3);
    let empty_id=source_carts[0].id; let loaded_id=source_carts[1].id;
    assert_eq!(l.place_cart(RailLane::Lower,0.0), Err(RailBuildError::CartLimit));
    let mut rails=l.machines.rails().clone();
    rails.carts.iter_mut().find(|c|c.id==loaded_id).unwrap().cargo.insert(l.regolith,17);
    l.machines.restore_rails(rails.save()).unwrap();
    assert_eq!(l.machines.take_rail_depot_cart(sink,empty_id),Err(RailBuildError::NotFound));
    assert_eq!(l.machines.take_rail_depot_cart(source,loaded_id),Err(RailBuildError::InUse));
    l.machines.take_rail_depot_cart(source,empty_id).unwrap();
    assert_eq!(l.machines.take_rail_depot_cart(source,empty_id),Err(RailBuildError::NotFound));
    assert_eq!(l.in_carts(),17);
    assert_eq!(l.machines.rail_depot_status(sink).unwrap().line_count,6);
    l.machines.add_rail_depot_cart(sink).unwrap();
    assert_eq!(l.machines.rail_depot_status(source).unwrap().line_count,7);
    for _ in 0..900 {
        l.tick(1);
        assert_eq!(l.stock(l.a)+l.in_carts()+l.stock(l.b),17);
    }
    assert_eq!(l.stock(l.b),17);
    assert_eq!(l.machines.rail_depot_status(sink).unwrap().line_count,7);
}

#[test]
fn depot_take_rejects_moving_cart_and_add_requires_complete_line() {
    let mut l=line();
    let source=RailEndpoint::Port {machine:l.a,kind:PortKind::Output};
    let sink=RailEndpoint::Port {machine:l.b,kind:PortKind::Input};
    l.machines.add_rail_depot_cart(sink).unwrap();
    let id=l.machines.rail_depot_carts(sink)[0].id;
    l.tick(1);
    assert!(matches!(l.machines.rails().carts()[0].phase,RailCartPhase::Travelling));
    assert_eq!(l.machines.take_rail_depot_cart(sink,id),Err(RailBuildError::NotFound));
    l.machines.remove_rail_cart(id).unwrap();
    l.machines.remove_rail(l.section).unwrap();
    let status=l.machines.rail_depot_status(source).unwrap();
    assert!(!status.complete_line && status.line_count==0);
    assert_eq!(l.machines.add_rail_depot_cart(source),Err(RailBuildError::IncompleteLine));
}

#[test]
fn cart_limit_does_not_exceed_depot_capacity() {
    let mut l = line_with_length(9.0);
    let spacing = crate::rail::CART_SPACING_M + 0.05;
    for i in 0..DEPOT_CAPACITY {
        l.place_cart(RailLane::Lower, i as f32 * spacing).unwrap();
    }
    assert_eq!(l.place_cart(RailLane::Lower, DEPOT_CAPACITY as f32 * spacing), Err(RailBuildError::CartLimit));
}

#[test]
fn empty_container_detaches_line_and_empty_depot_without_dangling_endpoints() {
    let mut l = line();
    l.place_cart(RailLane::Lower, 0.0).unwrap();
    l.tick(900);
    let cell = l.cell(l.a);
    assert!(l.machines.remove_at(&mut l.world, cell));
    assert!(l.machines.rails().carts().is_empty());
    assert!(matches!(l.machines.rails().sections()[0].from, RailEndpoint::Ground { .. }));
    l.machines.restore_rails(l.machines.rails_save()).unwrap();
    l.machines.remove_rail(l.section).unwrap();
}

#[test]
fn section_demolition_retires_empty_carts_but_protects_cargo() {
    let mut l = line();
    l.place_cart(RailLane::Lower, 0.0).unwrap();
    l.machines.remove_rail(l.section).unwrap();
    assert!(l.machines.rails().carts().is_empty());
    let mut l = line();
    let materials = l.world.materials().clone();
    l.machines.inventory_add(l.a, l.regolith, 5, &materials);
    l.place_cart(RailLane::Lower, 0.0).unwrap();
    for _ in 0..900 {
        l.tick(1);
        if l.in_carts() > 0 { break; }
    }
    assert_eq!(l.in_carts(), 5);
    assert_eq!(l.machines.remove_rail(l.section), Err(RailBuildError::InUse));
    let cell = l.cell(l.a);
    assert!(!l.machines.remove_at(&mut l.world, cell));
    assert_eq!(l.in_carts(), 5);
    assert_eq!(l.machines.rails().sections().len(), 1);
}

#[test]
fn empty_cart_waits_for_cargo_and_reports_why() {
    let mut l = line();
    l.place_cart(RailLane::Lower, 0.0).unwrap();
    l.tick(400);
    let cart = l.machines.rails().carts()[0].clone();
    assert!(matches!(cart.phase, RailCartPhase::Parked { .. }));
    assert_eq!(l.machines.rail_cart_wait(&cart), Some(RailWait::NoCargo));
    let materials = l.world.materials().clone();
    l.machines.inventory_add(l.a, l.regolith, 10, &materials);
    l.tick(900);
    assert_eq!(l.stock(l.b), 10, "parked cart picks up cargo when it appears");
}
