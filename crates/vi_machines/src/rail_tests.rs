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
fn line() -> Line {
    let mut world = small_world(128);
    let regolith = world.materials().require("regolith").unwrap();
    let mut machines = system(&world);
    let centre = ground_point(&world, IVec3::ZERO);
    level_ground(&mut world, centre, 30.0, centre.y);
    let origin = centre + Vec3::Y * vox(1.0);
    let spacing_m = MachineKind::Container.size_m(0.0).z + 2.0 * crate::rail_geometry::PORT_REACH_M + 6.0;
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
    for d in [0.0, 3.0, 6.0] { l.place_cart(RailLane::Lower, d).unwrap(); }
    let end = l.machines.rails().sections()[0].path.len_m();
    l.place_cart(RailLane::Upper, end - 0.5).unwrap();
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
fn cart_limit_is_seven_per_line_and_depots_hold_four() {
    let mut l = line();
    let mut placed = 0;
    let mut last = Ok(());
    for i in 0..20 {
        last = l.place_cart(if i % 2 == 0 { RailLane::Lower } else { RailLane::Upper }, (i / 2) as f32 * (crate::rail::CART_SPACING_M + 0.05));
        if last.is_err() { break; }
        placed += 1;
    }
    assert_eq!(placed, 7);
    assert!(matches!(last, Err(RailBuildError::CartLimit | RailBuildError::DepotFull)));
    assert_eq!(l.machines.rails().carts().len(), 7);
    assert!(DEPOT_CAPACITY * 2 >= 7);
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
