//! Cargo rocket on its launch pad: the only buyer of what the moon gives up.
//!
//! Loose matter enters through four bays at the rocket's foot: belts and elevators dump onto
//! the intake in front of a bay, and grains blown by the vacuum or poured from the bucket are
//! pulled in while they fly past a bay mouth. Once the quota is aboard the bays shut, the
//! engines light and the rocket leaves for [`FLIGHT_S`] seconds. The cargo leaves the moon at
//! lift-off; its price is paid on touchdown, together with a larger quota.

use std::collections::{BTreeMap, HashSet};
use std::f32::consts::PI;

use glam::{IVec3, Quat, Vec3};
use vi_core::{MaterialId, MaterialRegistry, AIR};
use vi_moon::{Cargo, MassProfile};
use vi_world::World;

use super::{obb_cells, CellSet, Obb, Palette, Visual, Xform, BLOCK_M, TICK_HZ};

/// Half the rocket's footprint, metres: three building blocks across, so a belt beside it
/// joins its grid with the middle block in front of a bay.
pub const ROCKET_HALF_M: f32 = 1.5 * BLOCK_M;
/// From the pad to the antenna tip, metres: about 2.5 times the player's height.
pub const ROCKET_HEIGHT_M: f32 = 4.5;
/// Launch pad radius, metres.
pub const PAD_RADIUS_M: f32 = 4.0;
/// Lift-off to touchdown, seconds.
pub const FLIGHT_S: f32 = 60.0;

/// Depth of the open circular frame below the deck, metres.
const PAD_FOOTING_M: f32 = 3.0;
/// Rock and loose matter over the pad are cleared to this height, metres.
const PAD_CLEARANCE_M: f32 = 5.5;
/// Radius of the circular material-collection zone, metres. The white voxel ring marks its edge.
const EXTRACTION_RADIUS_M: f32 = 1.25;
/// Height above the deck searched for loose matter, metres.
const EXTRACTION_HEIGHT_M: f32 = PAD_CLEARANCE_M;
/// Loose voxels moved into the rocket's receivers per machine tick.
const EXTRACTION_PER_TICK: usize = 16;
/// Speed of the visible stream into a rocket receiver, metres per second.
const EXTRACTION_SPEED_M_S: f32 = 2.5;
const PAD_GRATE_SPACING_VOXELS: i32 = 5;
const PAD_FRAME_POSTS: usize = 64;
const PAD_FRAME_WIDTH_M: f32 = 0.12;
const PAD_BRACE_WIDTH_M: f32 = 0.1;
const PAD_BRACE_HEIGHT_M: f32 = 1.5;
/// Crater floor depth below the deck, metres: the open frame stands on it. The floor is a
/// sphere about the moon's centre, so it is level for gravity everywhere instead of a plane
/// that would climb the curvature away from the pad.
const CRATER_DEPTH_M: f32 = PAD_FOOTING_M;
/// Arc radius of the level crater floor, metres; it leaves room past the foot of the stairs.
const CRATER_FLOOR_RADIUS_M: f32 = 10.0;
/// Rise of the crater wall per metre outward. Gentler than one voxel up per voxel across,
/// so no exposed wall grain has a free cell diagonally below it and the slope does not slide.
const CRATER_WALL_SLOPE: f32 = 0.4;
/// Relief above the deck level that the wall still cuts through at its outer edge, metres.
const CRATER_RELIEF_M: f32 = 2.0;
/// Stairs from the crater floor up to the deck on the four bay sides, metres. The riser
/// stays well under the player's step height.
const STAIR_HALF_WIDTH_M: f32 = 0.6;
const STAIR_RISE_M: f32 = 0.25;
const STAIR_RUN_M: f32 = 0.3;
/// Orange nosing along the outer edge of every tread, metres.
const STAIR_NOSING_M: f32 = 0.06;

/// Apothem of the twelve-sided body, metres.
const BODY_R: f32 = 0.70;
/// Top of the cylindrical body and of the nose cone, metres.
const BODY_TOP_M: f32 = 2.62;
const NOSE_TOP_M: f32 = 3.75;
/// Collision of the nose: an octagon of this apothem up to [`NOSE_HULL_TOP_M`], metres.
const NOSE_HULL_R: f32 = 0.45;
const NOSE_HULL_TOP_M: f32 = 3.5;
/// Bay opening on each side: half width and bottom/top, metres. Low enough for a belt on the
/// pad to dump into.
const BAY_HALF_W: f32 = 0.22;
const BAY_Y0: f32 = 0.32;
const BAY_Y1: f32 = 0.86;
const BAY_DISPLAY_COLUMNS: usize = 8;
const BAY_DISPLAY_ROWS: usize = 10;
/// Intake in front of each bay, metres: half width, top, and reach out from the hull. It
/// covers the last block of a belt that points at the bay.
const INTAKE_HALF_W: f32 = 0.45;
const INTAKE_TOP_M: f32 = 1.1;
const INTAKE_REACH_M: f32 = 0.6;
/// Grains in flight within this distance of a bay mouth are pulled in, metres.
const CATCH_RADIUS_M: f32 = 0.7;

/// First quota, kg, and its growth per flight.
const FIRST_QUOTA_KG: f64 = 5000.0;
const QUOTA_GROWTH: f64 = 1.5;
/// Phase lengths, seconds.
const CLOSING_S: f32 = 2.0;
const COUNTDOWN_S: f32 = 3.0;
const OPENING_S: f32 = 2.0;
/// Climb after lift-off and descent before touchdown, seconds, at [`THRUST_M_S2`].
const ASCENT_S: f32 = 8.0;
const DESCENT_S: f32 = 8.0;
const THRUST_M_S2: f32 = 3.0;
/// Hologram centre above the antenna tip, metres.
const HOLOGRAM_ABOVE_M: f32 = 0.9;
/// Hologram fades out over this part of the closing, seconds.
const HOLOGRAM_FADE_S: f32 = 0.5;
/// How far the lower receiver flaps fold down and out when open, radians.
const DOOR_OPEN_RAD: f32 = 100.0 * PI / 180.0;

/// What the rocket is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RocketPhase {
    /// Bays open: takes cargo until the quota is aboard.
    Loading,
    /// Bays shutting, hologram off.
    Closing,
    /// Engines lit on the pad.
    Countdown,
    /// Off the pad: climbing, away, then landing.
    Flight,
    /// Landed and paid; bays opening for the next quota.
    Opening,
}

/// Rocket state for the HUD and its hologram.
#[derive(Clone, Copy, Debug)]
pub struct RocketStatus {
    pub phase: RocketPhase,
    pub loaded_kg: f64,
    pub quota_kg: f64,
    /// Sale price of the cargo aboard, credits.
    pub value: f64,
    /// Seconds left in the current phase; for a flight, until touchdown.
    pub seconds_left: f32,
    /// Hologram opacity, 0..1.
    pub hologram: f32,
    /// Hologram centre, world voxels.
    pub hologram_at: Vec3,
    /// The rocket's up.
    pub up: Vec3,
    /// Flights completed.
    pub flights: u32,
    /// Credits paid on the last touchdown.
    pub last_payment: f64,
}

/// Cargo and flight state of one rocket.
#[derive(Clone, Debug)]
pub(super) struct Rocket {
    pub contents: BTreeMap<MaterialId, u32>,
    pub mass_kg: f64,
    pub value: f64,
    pub quota_kg: f64,
    pub phase: RocketPhase,
    /// Machine tick the phase began on.
    since: u64,
    flights: u32,
    /// Price of the cargo in flight, paid on touchdown.
    payment: f64,
    last_payment: f64,
    /// Cargo already routed into each of the four closable receivers.
    compartments: [BTreeMap<MaterialId, u32>; 4],
    compartment_mass_kg: [f64; 4],
    next_compartment: usize,
}

/// Fixed cells of a rocket.
pub(super) struct RocketLayout {
    /// Cells in front of the bays, taken while loading.
    intake: CellSet,
    /// Bay mouths, world voxels: grains flying near one are pulled in.
    mouths: Vec<Vec3>,
    /// Hull cells; air while the rocket is away.
    hull: Vec<IVec3>,
    extractor: ExtractorLayout,
}

/// Pickup area and the four receiver mouths built into the rocket.
struct ExtractorLayout {
    pickup: CellSet,
    receivers: [Vec3; 4],
}

impl Rocket {
    pub fn new(tick: u64) -> Self {
        Self {
            contents: BTreeMap::new(),
            mass_kg: 0.0,
            value: 0.0,
            quota_kg: FIRST_QUOTA_KG,
            phase: RocketPhase::Loading,
            since: tick,
            flights: 0,
            payment: 0.0,
            last_payment: 0.0,
            compartments: std::array::from_fn(|_| BTreeMap::new()),
            compartment_mass_kg: [0.0; 4],
            next_compartment: 0,
        }
    }

    /// Overrides the current quota; for tests and debugging.
    pub fn set_quota(&mut self, kg: f64) {
        self.quota_kg = kg;
    }

    /// Starts the launch with whatever is aboard; a loading rocket only. Test aid.
    pub fn send_off(&mut self, tick: u64) {
        if self.phase == RocketPhase::Loading {
            self.enter(RocketPhase::Closing, tick);
        }
    }

    fn elapsed_s(&self, tick: u64, alpha: f32) -> f32 {
        (tick.saturating_sub(self.since) as f32 + alpha) / TICK_HZ
    }

    fn enter(&mut self, phase: RocketPhase, tick: u64) {
        self.phase = phase;
        self.since = tick;
    }

    fn load(
        &mut self,
        materials: &MaterialRegistry,
        voxel_m3: f64,
        material: MaterialId,
        compartment: usize,
    ) {
        let m = materials.get(material);
        *self.contents.entry(material).or_insert(0) += 1;
        *self.compartments[compartment].entry(material).or_insert(0) += 1;
        let mass_kg = MassProfile::kg(voxel_m3, m.density);
        self.mass_kg += mass_kg;
        self.compartment_mass_kg[compartment] += mass_kg;
        self.value += m.price as f64;
    }

    fn next_compartment(&mut self) -> usize {
        let compartment = self.next_compartment;
        self.next_compartment = (compartment + 1) % self.compartments.len();
        compartment
    }

    fn unload(&mut self) {
        self.contents.clear();
        for compartment in &mut self.compartments {
            compartment.clear();
        }
        self.compartment_mass_kg = [0.0; 4];
        self.mass_kg = 0.0;
        self.value = 0.0;
    }

    /// Bay doors: 1 open, 0 shut.
    fn doors(&self, t: f32) -> f32 {
        match self.phase {
            RocketPhase::Loading => 1.0,
            RocketPhase::Closing => 1.0 - (t / CLOSING_S).min(1.0),
            RocketPhase::Opening => (t / OPENING_S).min(1.0),
            RocketPhase::Countdown | RocketPhase::Flight => 0.0,
        }
    }

    fn hologram(&self, t: f32) -> f32 {
        match self.phase {
            RocketPhase::Loading => 1.0,
            RocketPhase::Closing => 1.0 - (t / HOLOGRAM_FADE_S).min(1.0),
            RocketPhase::Opening => (t / OPENING_S).min(1.0),
            RocketPhase::Countdown | RocketPhase::Flight => 0.0,
        }
    }

    /// Height over the pad, metres; `None` while out of sight.
    fn altitude_m(&self, t: f32) -> Option<f32> {
        if self.phase != RocketPhase::Flight {
            return Some(0.0);
        }
        if t < ASCENT_S {
            Some(0.5 * THRUST_M_S2 * t * t)
        } else if t > FLIGHT_S - DESCENT_S {
            let left = (FLIGHT_S - t).max(0.0);
            Some(0.5 * THRUST_M_S2 * left * left)
        } else {
            None
        }
    }

    /// Engine flame length, metres.
    fn flame_m(&self, t: f32) -> f32 {
        let flicker = 0.85 + 0.15 * (t * 47.0).sin() * (t * 13.0).cos();
        match self.phase {
            RocketPhase::Countdown => (0.15 + 0.25 * (t / COUNTDOWN_S)) * flicker,
            RocketPhase::Flight if self.altitude_m(t).is_some() => 1.3 * flicker,
            _ => 0.0,
        }
    }

    pub fn status(&self, x: Xform, tick: u64) -> RocketStatus {
        let t = self.elapsed_s(tick, 0.0);
        let length = match self.phase {
            RocketPhase::Loading => t,
            RocketPhase::Closing => CLOSING_S,
            RocketPhase::Countdown => COUNTDOWN_S,
            RocketPhase::Flight => FLIGHT_S,
            RocketPhase::Opening => OPENING_S,
        };
        RocketStatus {
            phase: self.phase,
            loaded_kg: self.mass_kg,
            quota_kg: self.quota_kg,
            value: self.value,
            seconds_left: (length - t).max(0.0),
            hologram: self.hologram(t),
            hologram_at: x.to_world(Vec3::Y * (ROCKET_HEIGHT_M + HOLOGRAM_ABOVE_M)),
            up: (x.rotation * Vec3::Y).normalize(),
            flights: self.flights,
            last_payment: self.last_payment,
        }
    }

    /// One machine tick. `owns` tells hull cells the rocket owns from seam cells of neighbours.
    /// Returns credits paid on touchdown.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        layout: &RocketLayout,
        world: &mut World,
        tick: u64,
        voxel_m: f32,
        hull_material: MaterialId,
        origin: Vec3,
        owns: impl Fn(IVec3) -> bool,
        scratch: &mut Vec<u32>,
    ) -> f64 {
        let t = self.elapsed_s(tick, 0.0);
        if self.phase == RocketPhase::Loading {
            self.extract(layout, world, voxel_m, scratch);
        }
        let materials = world.materials().clone();
        let voxel_m3 = (voxel_m as f64).powi(3);
        match self.phase {
            RocketPhase::Loading => {
                layout.intake.matching(world, |m| materials.is_granular(m), scratch);
                for &i in scratch.iter() {
                    let c = layout.intake.cells[i as usize];
                    let m = world.get(c);
                    if materials.is_granular(m) {
                        world.set(c, AIR);
                        let compartment = self.next_compartment();
                        self.load(&materials, voxel_m3, m, compartment);
                    }
                }
                // Flying grains are cargo already, outside the voxel ledger.
                for (compartment, &mouth) in layout.mouths.iter().enumerate() {
                    let receiver = layout.extractor.receivers[compartment];
                    for (position, m) in
                        world.catch_grains_with_positions(mouth, CATCH_RADIUS_M / voxel_m)
                    {
                        let start = position.floor().as_ivec3();
                        let duration = receiver_flight_ticks(position, receiver, voxel_m);
                        world.fly_to(start, receiver - Vec3::splat(0.5), m, duration);
                        self.load(&materials, voxel_m3, m, compartment);
                    }
                }
                if self.mass_kg >= self.quota_kg {
                    self.enter(RocketPhase::Closing, tick);
                }
            }
            RocketPhase::Closing if t >= CLOSING_S => self.enter(RocketPhase::Countdown, tick),
            RocketPhase::Countdown if t >= COUNTDOWN_S => {
                // Lift-off: the hull leaves the grid; the cells stay reserved so nothing is
                // built where the rocket lands.
                for &c in &layout.hull {
                    if owns(c) {
                        world.set(c, AIR);
                    }
                }
                if self.mass_kg > 0.0 {
                    world.body_mut().ship(Cargo { position: origin, mass_kg: self.mass_kg }, Vec3::ZERO);
                }
                self.payment = self.value;
                self.unload();
                self.enter(RocketPhase::Flight, tick);
            }
            RocketPhase::Flight if t >= FLIGHT_S => {
                // Touchdown: matter that slid onto the pad meanwhile goes aboard.
                for &c in &layout.hull {
                    if !owns(c) {
                        continue;
                    }
                    let m = world.get(c);
                    if materials.is_granular(m) {
                        let compartment = self.next_compartment();
                        self.load(&materials, voxel_m3, m, compartment);
                    }
                    if m != hull_material {
                        world.set(c, hull_material);
                    }
                }
                let paid = std::mem::take(&mut self.payment);
                self.last_payment = paid;
                self.flights += 1;
                self.quota_kg *= QUOTA_GROWTH;
                self.enter(RocketPhase::Opening, tick);
                return paid;
            }
            RocketPhase::Opening if t >= OPENING_S => self.enter(RocketPhase::Loading, tick),
            _ => {}
        }
        0.0
    }

    /// Pulls loose voxels from the marked deck circle into one of the rocket's open receivers.
    fn extract(
        &mut self,
        layout: &RocketLayout,
        world: &mut World,
        voxel_m: f32,
        scratch: &mut Vec<u32>,
    ) {
        let materials = world.materials().clone();
        let voxel_m3 = (voxel_m as f64).powi(3);
        layout.extractor.pickup.matching(world, |m| materials.is_granular(m), scratch);
        let mut moved = 0;
        for &index in scratch.iter() {
            if moved >= EXTRACTION_PER_TICK {
                break;
            }
            let source = layout.extractor.pickup.cells[index as usize];
            let material = world.get(source);
            if !world.set(source, AIR) {
                continue;
            }
            let compartment = self.next_compartment();
            let destination = layout.extractor.receivers[compartment];
            let start = source.as_vec3() + Vec3::splat(0.5);
            let duration = receiver_flight_ticks(start, destination, voxel_m);
            world.fly_to(source, destination - Vec3::splat(0.5), material, duration);
            self.load(&materials, voxel_m3, material, compartment);
            moved += 1;
        }
    }
}

fn receiver_flight_ticks(from: Vec3, to: Vec3, voxel_m: f32) -> u16 {
    ((to - from).length() * voxel_m / EXTRACTION_SPEED_M_S * TICK_HZ)
        .ceil()
        .clamp(4.0, 40.0) as u16
}

/// Box with its own turn in a frame of local metres.
fn turned(x: Xform, center: Vec3, half: Vec3, turn: Quat) -> Obb {
    Obb { center: x.to_world(center), half_extents: half * x.scale, rotation: x.rotation * turn }
}

/// Collision of the body and the nose: octagons as four crossed slabs each.
pub(super) fn hull_cells(x: Xform) -> Vec<IVec3> {
    let mut cells = HashSet::new();
    for (apothem, y0, y1) in [(BODY_R, 0.0, BODY_TOP_M), (NOSE_HULL_R, BODY_TOP_M, NOSE_HULL_TOP_M)] {
        let w = apothem * (PI / 8.0).tan();
        for k in 0..4 {
            let obb = turned(
                x,
                Vec3::Y * ((y0 + y1) * 0.5),
                Vec3::new(apothem, (y1 - y0) * 0.5, w),
                Quat::from_rotation_y(k as f32 * PI / 4.0),
            );
            cells.extend(obb_cells(&obb));
        }
    }
    let mut cells: Vec<IVec3> = cells.into_iter().collect();
    cells.sort_by_key(|c| (c.y, c.z, c.x));
    cells
}

/// Frame of the bay facing local direction `k` × 90° about up.
fn face(x: Xform, k: usize) -> Xform {
    Xform { rotation: x.rotation * Quat::from_rotation_y(k as f32 * PI * 0.5), ..x }
}

pub(super) fn layout(x: Xform, hull: &HashSet<IVec3>) -> RocketLayout {
    let mut intake = Vec::new();
    let mut mouths = Vec::new();
    for k in 0..4 {
        let f = face(x, k);
        intake.extend(f.cells(
            Vec3::new(-INTAKE_HALF_W, 0.0, BODY_R - 0.1),
            Vec3::new(INTAKE_HALF_W, INTAKE_TOP_M, BODY_R + INTAKE_REACH_M),
            &HashSet::new(),
            |l| l.y,
        ));
        mouths.push(f.to_world(Vec3::new(0.0, (BAY_Y0 + BAY_Y1) * 0.5, BODY_R + 0.25)));
    }
    let pickup = x
        .cells(
            Vec3::new(-EXTRACTION_RADIUS_M, 0.0, -EXTRACTION_RADIUS_M),
            Vec3::new(EXTRACTION_RADIUS_M, EXTRACTION_HEIGHT_M, EXTRACTION_RADIUS_M),
            &HashSet::new(),
            |l| l.y,
        )
        .into_iter()
        .filter(|&c| {
            let l = x.to_local(c.as_vec3() + Vec3::splat(0.5));
            l.x * l.x + l.z * l.z <= EXTRACTION_RADIUS_M * EXTRACTION_RADIUS_M && l.y >= 0.0
        })
        .collect();
    let receivers = std::array::from_fn(|k| {
        face(x, k).to_world(Vec3::new(0.0, (BAY_Y0 + BAY_Y1) * 0.5, BODY_R + 0.02))
    });
    let mut hull: Vec<IVec3> = hull.iter().copied().collect();
    hull.sort_by_key(|c| (c.y, c.z, c.x));
    RocketLayout {
        intake: CellSet::new(intake),
        mouths,
        hull,
        extractor: ExtractorLayout { pickup: CellSet::new(pickup), receivers },
    }
}

/// Builds the launch site: a level crater, the open metal deck on its orange frame over the
/// crater floor, and stairs from the floor up to the deck on all four sides.
pub(super) fn build_pad(x: Xform, world: &mut World, pal: &Palette) {
    let crater = Crater::new(x, world);
    carve_crater(&crater, world);
    let r = PAD_RADIUS_M;
    // The floor sinks below the deck plane towards the rim, so posts reach a little deeper.
    let obb = x.obb(Vec3::new(-r, -PAD_FOOTING_M - 1.0, -r), Vec3::new(r, PAD_CLEARANCE_M, r));
    let materials = world.materials().clone();
    let voxel_m = 1.0 / x.scale;
    for c in obb_cells(&obb) {
        let l = x.to_local(c.as_vec3() + Vec3::splat(0.5));
        if l.x * l.x + l.z * l.z > r * r {
            continue;
        }
        let m = world.get(c);
        if l.y >= 0.0 {
            if l.y <= voxel_m * 0.55 && !materials.is_machine(m) {
                if let Some(material) = pad_surface_material(l.x, l.z, voxel_m, pal) {
                    world.set(c, material);
                    continue;
                }
            }
            if m != AIR && !materials.is_machine(m) {
                world.set(c, AIR);
            }
        } else if l.y >= -voxel_m * 1.55 && l.x.hypot(l.z) <= EXTRACTION_RADIUS_M + voxel_m {
            // A closed plate under the collection circle: loose matter stops in the grate cells
            // over it, where the rocket pulls it in, instead of dropping to the crater floor.
            if !materials.is_machine(m) {
                world.set(c, pad_surface_material(l.x, l.z, voxel_m, pal).unwrap_or(pal.grate));
            }
        } else if l.y >= -voxel_m * 0.55 {
            if !materials.is_machine(m) {
                if let Some(material) = pad_surface_material(l.x, l.z, voxel_m, pal) {
                    world.set(c, material);
                }
            }
        } else if underframe_voxel(l.x, l.y, l.z, crater.above_floor(c)) {
            world.set(c, pal.pad);
        }
    }
    build_stairs(x, &crater, world, pal);
}

/// Level crater around the pad, in world voxels. Distances along the floor are arcs on the
/// floor sphere, so the floor and the wall follow the moon's curvature.
struct Crater {
    center: Vec3,
    /// Outward unit vector through the pad.
    axis: Vec3,
    floor_r: f32,
    floor_arc: f32,
    /// Arc distance where the wall stops cutting.
    outer_arc: f32,
}

impl Crater {
    fn new(x: Xform, world: &World) -> Self {
        let center = world.center();
        let deck_r = (x.origin - center).length();
        let floor_r = deck_r - CRATER_DEPTH_M * x.scale;
        let floor_arc = CRATER_FLOOR_RADIUS_M * x.scale;
        let outer_arc = floor_arc + (CRATER_DEPTH_M + CRATER_RELIEF_M) / CRATER_WALL_SLOPE * x.scale;
        Self { center, axis: (x.origin - center) / deck_r, floor_r, floor_arc, outer_arc }
    }

    /// Distance from the moon centre and arc distance from the pad axis of `p`.
    fn polar(&self, p: Vec3) -> (f32, f32) {
        let v = p - self.center;
        let r = v.length();
        let angle = v.cross(self.axis).length().atan2(v.dot(self.axis));
        (r, angle * self.floor_r)
    }

    /// Radius of the carved surface at arc distance `s`: the floor, then the rising wall.
    fn surface_r(&self, s: f32) -> f32 {
        self.floor_r + (s - self.floor_arc).max(0.0) * CRATER_WALL_SLOPE
    }

    fn above_floor(&self, c: IVec3) -> bool {
        (c.as_vec3() + Vec3::splat(0.5) - self.center).length() >= self.floor_r
    }
}

/// Removes natural matter above the crater surface. Buildings are left in place; nothing is
/// woken, the carved slopes stay as cut until something disturbs them.
fn carve_crater(crater: &Crater, world: &mut World) {
    let materials = world.materials().clone();
    let generator = world.generator().clone();
    let reach = Vec3::splat(crater.outer_arc * 1.1 + 64.0);
    let pad = crater.center + crater.axis * crater.floor_r;
    let may_edit = |centre: Vec3, radius: f32| {
        let (r, s) = crater.polar(centre);
        if r <= radius {
            return true;
        }
        let spread = (radius / r).min(1.0).asin() * crater.floor_r;
        let s_near = (s - spread).max(0.0);
        // Beyond the wall, entirely under the carved surface, or entirely in the sky.
        s_near <= crater.outer_arc
            && r + radius >= crater.surface_r(s_near)
            && r - radius <= generator.surface_radius(centre - crater.center) + 2.0 * radius + 16.0
    };
    world.rewrite_quiet(
        (pad - reach).floor().as_ivec3(),
        (pad + reach).ceil().as_ivec3(),
        may_edit,
        |c, old| {
            if old == AIR || materials.is_machine(old) {
                return None;
            }
            let (r, s) = crater.polar(c.as_vec3() + Vec3::splat(0.5));
            (s <= crater.outer_arc && r >= crater.surface_r(s)).then_some(AIR)
        },
    );
}

/// Straight flights from the crater floor to the deck edge in front of each bay: metal treads
/// with an orange nosing. Each tread is solid down to the floor.
fn build_stairs(x: Xform, crater: &Crater, world: &mut World, pal: &Palette) {
    let start = PAD_RADIUS_M - PAD_FRAME_WIDTH_M;
    let steps = ((CRATER_DEPTH_M + 1.0) / STAIR_RISE_M).ceil();
    let end = PAD_RADIUS_M + steps * STAIR_RUN_M;
    for k in 0..4 {
        let f = face(x, k);
        let obb = f.obb(
            Vec3::new(-STAIR_HALF_WIDTH_M, -CRATER_DEPTH_M - 1.5, start),
            Vec3::new(STAIR_HALF_WIDTH_M, 0.0, end),
        );
        for c in obb_cells(&obb) {
            if world.get(c) != AIR || !crater.above_floor(c) {
                continue;
            }
            let l = f.to_local(c.as_vec3() + Vec3::splat(0.5));
            let step = ((l.z - PAD_RADIUS_M) / STAIR_RUN_M).floor().max(0.0);
            let top = -(step + 1.0) * STAIR_RISE_M;
            if l.y > top {
                continue;
            }
            let nosing = l.z >= PAD_RADIUS_M + (step + 1.0) * STAIR_RUN_M - STAIR_NOSING_M && l.y > top - STAIR_NOSING_M;
            world.set_quiet(c, if nosing { pal.pad } else { pal.grate });
        }
    }
}

/// Orange perimeter frame, posts down to the crater floor and sparse cross braces under the
/// open deck. `above_floor` is false for cells in the floor, which posts must not replace.
fn underframe_voxel(x: f32, y: f32, z: f32, above_floor: bool) -> bool {
    let radius = x.hypot(z);
    if radius > PAD_RADIUS_M {
        return false;
    }
    let frame_radius = PAD_RADIUS_M - PAD_FRAME_WIDTH_M * 0.5;
    let radial_dist = (radius - frame_radius).abs();
    let half_width = PAD_FRAME_WIDTH_M * 0.5;
    let around_ring = radial_dist <= half_width;
    let levels = [-PAD_FOOTING_M, -2.0, -1.0];
    if around_ring && levels.iter().any(|&level| (y - level).abs() <= half_width) {
        return true;
    }
    let angle = z.atan2(x);
    let post = (angle / std::f32::consts::TAU * PAD_FRAME_POSTS as f32).round();
    let post_angle = post * std::f32::consts::TAU / PAD_FRAME_POSTS as f32;
    let post_distance = (angle - post_angle).sin().abs() * radius;
    if around_ring && above_floor && y <= 0.0 && post_distance <= half_width {
        return true;
    }
    // Eight narrow spokes brace the deck halfway down while leaving most of the lunar surface
    // beneath it open for excavation.
    if (y + PAD_BRACE_HEIGHT_M).abs() > PAD_BRACE_WIDTH_M * 0.5 || radius < 0.75 {
        return false;
    }
    (0..8).any(|k| {
        let turn = Quat::from_rotation_y(k as f32 * PI * 0.25);
        let local = turn.inverse() * Vec3::new(x, 0.0, z);
        local.x.abs() <= PAD_BRACE_WIDTH_M * 0.5 && local.z <= frame_radius
    })
}

/// Voxelized deck: metal bars with open cells between them, plus metal and orange circular rails.
fn pad_surface_material(x: f32, z: f32, voxel_m: f32, pal: &Palette) -> Option<MaterialId> {
    let radius = x.hypot(z);
    if radius >= PAD_RADIUS_M - PAD_FRAME_WIDTH_M {
        return Some(pal.pad);
    }
    if (radius - EXTRACTION_RADIUS_M).abs() <= voxel_m * 0.75 {
        return Some(pal.light);
    }
    let grid_x = (x / voxel_m).round() as i32;
    let grid_z = (z / voxel_m).round() as i32;
    if grid_x.rem_euclid(PAD_GRATE_SPACING_VOXELS) == 0
        || grid_z.rem_euclid(PAD_GRATE_SPACING_VOXELS) == 0
    {
        Some(pal.grate)
    } else {
        None
    }
}

/// Draws boxes in a frame of local metres raised by `lift` world voxels.
struct Painter<'a> {
    x: Xform,
    lift: Vec3,
    out: &'a mut Vec<Visual>,
}

impl Painter<'_> {
    fn cuboid(&mut self, center: Vec3, half: Vec3, turn: Quat, material: MaterialId) {
        let mut obb = turned(self.x, center, half, turn);
        obb.center += self.lift;
        self.out.push(Visual { obb, material, block: 0.0 });
    }

    /// Regular prism with `2 * slabs` sides around the local axis `axis * Y`: crossed slabs
    /// whose corners are the polygon's vertices.
    fn prism(&mut self, center: Vec3, axis: Quat, apothem: f32, half_len: f32, slabs: usize, material: MaterialId) {
        let step = PI / slabs as f32;
        let w = apothem * (step * 0.5).tan();
        for k in 0..slabs {
            self.cuboid(center, Vec3::new(apothem, half_len, w), axis * Quat::from_rotation_y(k as f32 * step), material);
        }
    }

    /// Upright twelve-sided drum between heights `y0` and `y1`.
    fn drum(&mut self, apothem: f32, y0: f32, y1: f32, material: MaterialId) {
        self.prism(Vec3::Y * ((y0 + y1) * 0.5), Quat::IDENTITY, apothem, (y1 - y0) * 0.5, 6, material);
    }

    /// Bar from `a` to `b` with a square section of half side `r`.
    fn strut(&mut self, a: Vec3, b: Vec3, r: f32, turn: Quat, material: MaterialId) {
        let d = turn * (b - a);
        let along = Quat::from_rotation_arc(Vec3::Y, d.normalize());
        self.cuboid(turn * (a + b) * 0.5, Vec3::new(r, d.length() * 0.5, r), along, material);
    }
}

/// The rocket itself, for the current tick plus `alpha` of the next.
pub(super) fn rocket_visuals(x: Xform, rocket: &Rocket, tick: u64, alpha: f32, pal: &Palette, out: &mut Vec<Visual>) {
    let t = rocket.elapsed_s(tick, alpha);
    let Some(altitude) = rocket.altitude_m(t) else { return };
    let up = x.rotation * Vec3::Y;
    let mut p = Painter { x, lift: up * (altitude * x.scale), out };
    let doors = rocket.doors(t);
    let lit = rocket.hologram(t) > 0.5;

    // Engine bell, skirt and the twelve-sided body with its blue band.
    p.drum(0.34, 0.0, 0.04, pal.dark);
    p.drum(0.28, 0.04, 0.22, pal.dark);
    p.drum(BODY_R + 0.02, 0.22, 0.30, pal.dark);
    p.drum(BODY_R, 0.30, 1.05, pal.white);
    p.drum(BODY_R + 0.006, 1.05, 1.35, pal.blue);
    p.drum(BODY_R, 1.35, 2.50, pal.white);
    p.drum(BODY_R + 0.01, 2.50, BODY_TOP_M, pal.dark);
    // Nose cone in steps, a dark cap and the antenna with its beacon.
    let steps = 6;
    let h = (NOSE_TOP_M - BODY_TOP_M) / steps as f32;
    for i in 0..steps {
        let s = i as f32 / (steps - 1) as f32;
        let apothem = BODY_R - 0.04 + (0.20 - (BODY_R - 0.04)) * s;
        let y0 = BODY_TOP_M + i as f32 * h;
        p.drum(apothem, y0, y0 + h, if i == 2 { pal.blue } else { pal.white });
    }
    p.drum(0.16, NOSE_TOP_M, NOSE_TOP_M + 0.1, pal.dark);
    let tip = ROCKET_HEIGHT_M - 0.07;
    p.cuboid(Vec3::Y * ((NOSE_TOP_M + 0.1 + tip) * 0.5), Vec3::new(0.015, (tip - NOSE_TOP_M - 0.1) * 0.5, 0.015), Quat::IDENTITY, pal.light);
    p.cuboid(Vec3::Y * (tip + 0.035), Vec3::splat(0.035), Quat::IDENTITY, if lit { pal.glow } else { pal.dark });

    // Porthole over the front bay, ladder beside it.
    let along_z = Quat::from_rotation_x(PI * 0.5);
    p.prism(Vec3::new(0.0, 1.9, BODY_R + 0.01), along_z, 0.25, 0.03, 6, pal.light);
    p.prism(Vec3::new(0.0, 1.9, BODY_R + 0.03), along_z, 0.18, 0.025, 6, pal.glass);
    let ladder = Quat::from_rotation_y(PI / 6.0);
    for side in [-0.09, 0.09] {
        p.cuboid(ladder * Vec3::new(side, 1.35, BODY_R + 0.04), Vec3::new(0.012, 0.5, 0.012), ladder, pal.stripe);
    }
    for k in 0..6 {
        p.cuboid(ladder * Vec3::new(0.0, 0.95 + k as f32 * 0.16, BODY_R + 0.04), Vec3::new(0.09, 0.01, 0.01), ladder, pal.stripe);
    }

    // Landing legs on the diagonals.
    for k in 0..4 {
        let turn = Quat::from_rotation_y(PI * 0.25 + k as f32 * PI * 0.5);
        let (joint, knee, foot) = (Vec3::new(0.0, 0.95, BODY_R - 0.05), Vec3::new(0.0, 0.35, BODY_R + 0.02), Vec3::new(0.0, 0.06, 1.0));
        p.strut(joint, foot, 0.035, turn, pal.light);
        p.strut(knee, foot, 0.025, turn, pal.dark);
        p.cuboid(turn * joint, Vec3::splat(0.06), turn, pal.dark);
        p.cuboid(turn * Vec3::new(0.0, 0.03, 1.0), Vec3::new(0.11, 0.03, 0.11), turn, pal.dark);
    }

    // Four receivers with fixed side walls and a lower-hinged flap that folds down and out.
    let (w, y0, y1) = (BAY_HALF_W, BAY_Y0, BAY_Y1);
    let half_h = (y1 - y0) * 0.5;
    for k in 0..4 {
        let turn = Quat::from_rotation_y(k as f32 * PI * 0.5);
        let at = |v: Vec3| turn * v;
        p.cuboid(at(Vec3::new(0.0, y0 + half_h, BODY_R - 0.025)), Vec3::new(w, half_h, 0.008), turn, pal.dark);
        for side in [-1.0, 1.0] {
            // Deep side cheeks make each intake a chute, not just a framed hole.
            p.cuboid(
                at(Vec3::new(side * (w - 0.025), y0 + half_h, BODY_R - 0.005)),
                Vec3::new(0.035, half_h, 0.11),
                turn,
                pal.stripe,
            );
        }
        p.cuboid(
            at(Vec3::new(0.0, y1 + 0.01, BODY_R + 0.01)),
            Vec3::new(w + 0.04, 0.02, 0.02),
            turn,
            pal.stripe,
        );
        for (slot, material) in receiver_display_materials(rocket, k).into_iter().enumerate() {
            let column = slot % BAY_DISPLAY_COLUMNS;
            let row = slot / BAY_DISPLAY_COLUMNS;
            let cell = Vec3::new(
                (column as f32 - (BAY_DISPLAY_COLUMNS as f32 - 1.0) * 0.5) * 0.05,
                y0 + 0.03 + row as f32 * 0.05,
                BODY_R + 0.005,
            );
            p.cuboid(at(cell), Vec3::splat(0.022), turn, material);
        }
        if lit {
            p.cuboid(at(Vec3::new(0.0, y1 - 0.03, BODY_R + 0.014)), Vec3::new(w - 0.03, 0.012, 0.004), turn, pal.glow);
        }
        let hinge = Vec3::new(0.0, y0, BODY_R + 0.035);
        let swing = Quat::from_rotation_x(DOOR_OPEN_RAD * doors);
        let door = hinge + swing * Vec3::new(0.0, half_h, 0.0);
        p.cuboid(at(door), Vec3::new(w + 0.03, half_h + 0.015, 0.018), turn * swing, pal.light);
        p.cuboid(at(hinge), Vec3::new(w + 0.045, 0.025, 0.028), turn, pal.dark);
    }

    // Exhaust: a glowing ring on the pad during the countdown, a long flame in flight.
    let flame = rocket.flame_m(t);
    if flame > 0.0 {
        if rocket.phase == RocketPhase::Countdown {
            p.drum(0.30 + flame * 0.3, 0.0, 0.03 + flame * 0.15, pal.spark);
        } else {
            p.prism(Vec3::Y * (-flame * 0.5), Quat::IDENTITY, 0.22, flame * 0.5, 6, pal.spark);
            p.prism(Vec3::Y * (-flame * 0.3), Quat::IDENTITY, 0.11, flame * 0.3, 3, pal.glow);
        }
    }
}

/// A compact voxel pile for each closable receiver; its fill level follows that compartment's load.
fn receiver_display_materials(rocket: &Rocket, compartment: usize) -> Vec<MaterialId> {
    let contents = &rocket.compartments[compartment];
    let total: u64 = contents.values().map(|&count| count as u64).sum();
    if total == 0 {
        return Vec::new();
    }
    let capacity = (rocket.quota_kg / 4.0).max(1.0);
    let visual_capacity = BAY_DISPLAY_COLUMNS * BAY_DISPLAY_ROWS;
    let displayed = (rocket.compartment_mass_kg[compartment] / capacity * visual_capacity as f64)
        .ceil()
        .clamp(0.0, visual_capacity as f64) as usize;
    let entries: Vec<(MaterialId, u64)> = contents
        .iter()
        .map(|(&material, &count)| (material, count as u64))
        .collect();
    let mut result = Vec::with_capacity(displayed);
    for slot in 0..displayed {
        let sample = (slot as u64 * total / displayed as u64).min(total - 1);
        let mut cumulative = 0;
        for &(material, count) in &entries {
            cumulative += count;
            if sample < cumulative {
                result.push(material);
                break;
            }
        }
    }
    result
}
