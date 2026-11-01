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
use serde::{Deserialize, Serialize};
use vi_core::{MaterialId, MaterialRegistry, AIR};
use vi_moon::{Cargo, MassProfile};
use vi_world::World;

// The rocket and its pad keep their own 0.5 m lattice, independent of the rail cell size.
use super::{obb_cells, CellSet, Obb, Palette, Visual, Xform, LEGACY_BLOCK_M as BLOCK_M, TICK_HZ};
use crate::progression::Reward;

/// Half the rocket's footprint, metres: six building blocks across.
pub const ROCKET_HALF_M: f32 = 3.0 * BLOCK_M;
/// Height rounded to the nearest model voxel after enlarging the original 4.5 m rocket.
pub const ROCKET_HEIGHT_M: f32 = 6.8;
const MODEL_SCALE: Vec3 = Vec3::new(2.0, 1.5, 2.0);
/// Blocks of the square deck on each side of the middle one: it is `2 * n + 1` blocks across.
const DECK_HALF_BLOCKS: i32 = 8;
/// Deck blocks whose grid offsets `|i| + |k|` exceed this are left out, cutting the corners.
const DECK_CHAMFER_BLOCKS: i32 = 14;
/// Half the side of the launch deck, metres: from the rocket's axis to the deck edge.
pub const PAD_RADIUS_M: f32 = (DECK_HALF_BLOCKS as f32 + 0.5) * BLOCK_M;
/// Position of the planet display's fixed projector in the rocket frame, metres.
pub const PLANET_PROJECTOR_LOCAL: Vec3 = Vec3::new(4.0 * BLOCK_M, 0.0, 4.0 * BLOCK_M);
/// Lift-off to touchdown, seconds.
pub const FLIGHT_S: f32 = 30.0;

/// Radius of the circular material-collection zone, metres. A white ring on the deck marks it.
const EXTRACTION_RADIUS_M: f32 = 2.25;
/// Height above the deck searched for loose matter, metres.
const EXTRACTION_HEIGHT_M: f32 = 5.5;
/// Loose voxels moved into the rocket's receivers per machine tick.
const EXTRACTION_PER_TICK: usize = 16;
/// Speed of the visible stream into a rocket receiver, metres per second.
const EXTRACTION_SPEED_M_S: f32 = 2.5;
/// Segments and width of the ring marking the collection zone, metres.
const RING_SEGMENTS: usize = 48;
const RING_WIDTH_M: f32 = 0.06;
/// Deepest pillar under the deck, in blocks: footings on a sharply curved small moon.
const MAX_PILLAR_BLOCKS: i32 = 12;
/// Crater floor depth below the deck, metres: the pillars stand on it. The floor is a
/// sphere about the moon's centre, so it is level for gravity everywhere instead of a plane
/// that would climb the curvature away from the pad.
const CRATER_DEPTH_M: f32 = 3.0;
/// Arc radius of the level crater floor, metres; it leaves room past the foot of the stairs.
const CRATER_FLOOR_RADIUS_M: f32 = 10.0;
/// Rise of the crater wall per metre outward. Gentler than one voxel up per voxel across,
/// so no exposed wall grain has a free cell diagonally below it and the slope does not slide.
const CRATER_WALL_SLOPE: f32 = 0.4;
/// Relief above the deck level that the wall still cuts through at its outer edge, metres.
const CRATER_RELIEF_M: f32 = 2.0;
/// Blocks across each flight of stairs on either side of its middle.
const STAIR_HALF_BLOCKS: i32 = 1;
/// A flight ends once the floor is at most this far below its last tread, metres.
const STAIR_LANDING_M: f32 = 0.25;

/// Apothem of the twelve-sided body, metres.
const BODY_R: f32 = 0.70;
/// Top of the cylindrical body and of the nose cone, metres.
const BODY_TOP_M: f32 = 2.62;
const NOSE_TOP_M: f32 = 3.75;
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
/// Hologram fades out over this part of the closing, seconds.

/// How far the lower receiver flaps fold down and out when open, radians.
const DOOR_OPEN_RAD: f32 = 100.0 * PI / 180.0;

/// What the rocket is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
#[derive(Clone, Debug)]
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
    /// Flights completed.
    pub flights: u32,
    /// Credits paid on the last touchdown.
    pub last_payment: f64,
    /// Current quota number.
    pub quota: u32,
    /// Required materials and the amount already loaded, in voxels.
    pub requirements: Vec<QuotaRequirement>,
    /// Stable reward draw for the current quota.
    pub offers: Vec<Reward>,
    /// Selected card indices in `offers`.
    pub selected_offers: Vec<usize>,
    /// Human-readable result shown on each card.
    pub offer_labels: Vec<String>,
    /// Sequential result for the selected cards.
    pub selection_preview: Vec<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct QuotaRequirement {
    pub material: MaterialId,
    pub loaded: u32,
    pub required: u32,
}

/// Cargo and flight state of one rocket.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Rocket {
    pub contents: BTreeMap<MaterialId, u32>,
    pub mass_kg: f64,
    pub value: f64,
    pub quota_kg: f64,
    pub phase: RocketPhase,
    /// Machine tick the phase began on.
    since: u64,
    pub(super) flights: u32,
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

    fn loaded_equivalent(&self, source: MaterialId, compressed: &[MaterialId; 256]) -> u32 {
        let loose = self.contents.get(&source).copied().unwrap_or(0);
        let dense = compressed[source as usize];
        loose.saturating_add(if dense == AIR { 0 } else { self.contents.get(&dense).copied().unwrap_or(0).saturating_mul(3) })
    }

    pub(crate) fn remaining(&self, material: MaterialId, requirements: &BTreeMap<MaterialId, u32>, compressed: &[MaterialId; 256]) -> u32 {
        if requirements.iter().all(|(&m, &n)| self.loaded_equivalent(m, compressed) >= n) { return 0; }
        let source = compressed.iter().position(|&id| id != AIR && id == material).map(|i| i as MaterialId).unwrap_or(material);
        requirements.get(&source).map_or(u32::MAX, |&required| {
            let remaining = required.saturating_sub(self.loaded_equivalent(source, compressed));
            if source != material { remaining.div_ceil(3) } else { remaining }
        })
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

    /// Takes up to `count` voxels poured straight from a hand tool while the bays are open;
    /// returns how many went aboard.
    pub(crate) fn load_from_hand(&mut self, materials: &MaterialRegistry, voxel_m3: f64, material: MaterialId, count: u32) -> u32 {
        if self.phase != RocketPhase::Loading {
            return 0;
        }
        for _ in 0..count {
            let compartment = self.next_compartment();
            self.load(materials, voxel_m3, material, compartment);
        }
        count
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
            RocketPhase::Closing | RocketPhase::Countdown => 1.0,
            RocketPhase::Opening => (t / OPENING_S).min(1.0),
            RocketPhase::Flight => 0.0,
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

    pub fn status(
        &self,
        tick: u64,
        quota: u32,
        requirements: &BTreeMap<MaterialId, u32>,
        compressed: &[MaterialId; 256],
        offers: &[Reward],
        selected_offers: &[usize],
    ) -> RocketStatus {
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
            flights: self.flights,
            last_payment: self.last_payment,
            quota,
            requirements: requirements.iter().map(|(&material, &required)| QuotaRequirement {
                material: if compressed[material as usize] == AIR { material } else { compressed[material as usize] },
                loaded: self.loaded_equivalent(material, compressed),
                required,
            }).collect(),
            offers: offers.to_vec(),
            selected_offers: selected_offers.to_vec(),
            offer_labels: Vec::new(),
            selection_preview: Vec::new(),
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
        requirements: &BTreeMap<MaterialId, u32>,
        compressed: &[MaterialId; 256],
        offers: &[Reward],
        selected_offers: &[usize],
        owns: impl Fn(IVec3) -> bool,
        scratch: &mut Vec<u32>,
    ) -> f64 {
        let t = self.elapsed_s(tick, 0.0);
        if self.phase == RocketPhase::Loading {
            self.extract(layout, world, voxel_m, scratch, requirements, compressed);
        }
        let materials = world.materials().clone();
        let voxel_m3 = (voxel_m as f64).powi(3);
        match self.phase {
            RocketPhase::Loading => {
                layout.intake.matching(world, |m| materials.is_granular(m), scratch);
                for &i in scratch.iter() {
                    let c = layout.intake.cells[i as usize];
                    let m = world.get(c);
                    if materials.is_granular(m) && self.remaining(m, requirements, compressed) > 0 {
                        world.set(c, AIR);
                        let compartment = nearest_receiver(&layout.extractor.receivers, c.as_vec3());
                        self.load(&materials, voxel_m3, m, compartment);
                    }
                }
                // Flying grains are cargo already, outside the voxel ledger.
                for (compartment, &mouth) in layout.mouths.iter().enumerate() {
                    let receiver = layout.extractor.receivers[compartment];
                    let mut accepted = BTreeMap::<MaterialId, u32>::new();
                    let mut needed: u64 = requirements.iter().map(|(m, n)| n.saturating_sub(self.loaded_equivalent(*m, compressed)) as u64).sum();
                    let caught = world.catch_grains_matching(usize::MAX, |position, material| {
                        if needed == 0 { return false; }
                        if position.distance_squared(mouth) > (CATCH_RADIUS_M / voxel_m).powi(2) { return false; }
                        let taken = accepted.entry(material).or_default();
                        if *taken >= self.remaining(material, requirements, compressed) { return false; }
                        *taken += 1;
                        if requirements.contains_key(&material) { needed -= 1; }
                        true
                    });
                    for (position, m) in caught
                    {
                        let start = position.floor().as_ivec3();
                        let duration = receiver_flight_ticks(position, receiver, voxel_m);
                        world.fly_rocket_intake(start.as_vec3(), receiver - Vec3::splat(0.5), m, duration);
                        self.load(&materials, voxel_m3, m, compartment);
                    }
                }
                let quota_met = requirements.iter().all(|(material, required)| self.loaded_equivalent(*material, compressed) >= *required);
                let choices_needed = offers.len().min(1);
                let choices_done = selected_offers.len() >= choices_needed;
                if quota_met && choices_done {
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
                        let compartment = nearest_receiver(&layout.extractor.receivers, c.as_vec3());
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
        requirements: &BTreeMap<MaterialId, u32>,
        compressed: &[MaterialId; 256],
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
            if self.remaining(material, requirements, compressed) == 0 || !world.set(source, AIR) {
                continue;
            }
            let compartment = nearest_receiver(&layout.extractor.receivers, source.as_vec3());
            let destination = layout.extractor.receivers[compartment];
            let start = source.as_vec3() + Vec3::splat(0.5);
            let duration = receiver_flight_ticks(start, destination, voxel_m);
            world.fly_rocket_intake(source.as_vec3(), destination - Vec3::splat(0.5), material, duration);
            self.load(&materials, voxel_m3, material, compartment);
            moved += 1;
        }
    }
}

impl RocketLayout {
    pub(super) fn receiver_near(&self, from: Vec3) -> Vec3 {
        self.extractor.receivers[nearest_receiver(&self.extractor.receivers, from)]
    }
}

fn nearest_receiver(receivers: &[Vec3; 4], source: Vec3) -> usize {
    (0..4).min_by(|&a, &b| receivers[a].distance_squared(source).total_cmp(&receivers[b].distance_squared(source))).unwrap()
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

/// Rasterize the same enlarged model used for rendering, including its nose and legs.
/// Closed doors define the fixed hull; moving flaps and cargo do not reserve extra cells.
pub(super) fn hull_cells(x: Xform, pal: &Palette) -> Vec<IVec3> {
    let mut rocket = Rocket::new(0);
    rocket.phase = RocketPhase::Opening;
    let mut visuals = Vec::new();
    rocket_visuals(x, &rocket, 0, 0.0, pal, &mut visuals);
    let mut cells = HashSet::new();
    for visual in visuals {
        cells.extend(obb_cells(&visual.obb));
    }
    let mut cells: Vec<IVec3> = cells.into_iter().collect();
    cells.sort_by_key(|c| (c.y, c.z, c.x));
    cells
}

/// Frame of the bay facing local direction `k` × 90° about up.
fn face(x: Xform, k: usize) -> Xform {
    Xform { rotation: x.rotation * Quat::from_rotation_y(k as f32 * PI * 0.5), ..x }
}

/// Where a belt cell has to stand to feed bay `k`, and the way that belt runs: its front edge
/// meets the body wall, inside the bay's intake.
pub(super) fn belt_inputs(x: Xform) -> [(Vec3, Quat); 4] {
    std::array::from_fn(|k| {
        let f = face(x, k);
        (f.to_world(Vec3::new(0.0, 0.0, BODY_R * MODEL_SCALE.z + 0.25)), f.rotation * Quat::from_rotation_y(PI))
    })
}

pub(super) fn layout(x: Xform, hull: &HashSet<IVec3>) -> RocketLayout {
    let mut intake = Vec::new();
    let mut mouths = Vec::new();
    for k in 0..4 {
        let f = face(x, k);
        intake.extend(f.cells(
            Vec3::new(-INTAKE_HALF_W, 0.0, BODY_R * MODEL_SCALE.z - 0.1),
            Vec3::new(INTAKE_HALF_W, INTAKE_TOP_M, BODY_R * MODEL_SCALE.z + INTAKE_REACH_M),
            &HashSet::new(),
            |l| l.y,
        ));
        mouths.push(f.to_world(Vec3::new(0.0, (BAY_Y0 + BAY_Y1) * 0.5 * MODEL_SCALE.y, BODY_R * MODEL_SCALE.z + 0.25)));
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
        face(x, k).to_world(Vec3::new(0.0, (BAY_Y0 + BAY_Y1) * 0.5 * MODEL_SCALE.y, BODY_R * MODEL_SCALE.z + 0.02))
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

/// Bottom-centre origins (world voxels) of the launch site's blocks on the rocket's grid: a
/// square deck with cut corners one block under the rocket's foot, a girder under its rim and
/// across its middle, pillars from there down to the crater floor (a core under the rocket, a
/// pier behind each flight of stairs, one in each corner and four between them), and on the
/// four bay sides a flight of one-block steps from the deck edge down to the floor.
pub(super) fn pad_blocks(x: Xform, crater: &Crater) -> Vec<Vec3> {
    let n = DECK_HALF_BLOCKS;
    let on_deck = |i: i32, k: i32| i.abs() <= n && k.abs() <= n && i.abs() + k.abs() <= DECK_CHAMFER_BLOCKS;
    let pillar = |i: i32, k: i32| {
        let (a, b) = (i.abs().max(k.abs()), i.abs().min(k.abs()));
        let core = a <= 1;
        let pier = a >= n - 1 && b <= 1;
        let corner = (n - 2..n).contains(&a) && (n - 2..n).contains(&b);
        let middle = (3..=4).contains(&a) && (3..=4).contains(&b);
        core || pier || corner || middle
    };
    let at = |i: i32, level: i32, k: i32| x.to_world(Vec3::new(i as f32, level as f32, k as f32) * BLOCK_M);
    // Blocks from level `top` down until the foot is in the floor, which sinks away from the
    // axis on the curved moon.
    let column = |i: i32, k: i32, top: i32, out: &mut Vec<Vec3>| {
        for level in (top - MAX_PILLAR_BLOCKS..=top).rev() {
            out.push(at(i, level, k));
            if crater.height_m(at(i, level, k), x.scale) <= 0.025 {
                break;
            }
        }
    };
    let mut out = Vec::new();
    for k in -n..=n {
        for i in -n..=n {
            if !on_deck(i, k) {
                continue;
            }
            out.push(at(i, -1, k));
            let rim = [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().any(|&(di, dk)| !on_deck(i + di, k + dk));
            if pillar(i, k) {
                column(i, k, -2, &mut out);
            } else if rim || i == 0 || k == 0 {
                out.push(at(i, -2, k));
            }
        }
    }
    // Step `s` tops out `s` blocks below the deck; the flight ends near the floor.
    for face in 0..4 {
        let turn = |along: i32, across: i32| match face {
            0 => (across, along),
            1 => (along, -across),
            2 => (-across, -along),
            _ => (-along, across),
        };
        for step in 1..=MAX_PILLAR_BLOCKS {
            let (i, k) = turn(n + step, 0);
            if crater.height_m(at(i, -step, k), x.scale) <= STAIR_LANDING_M {
                break;
            }
            for across in -STAIR_HALF_BLOCKS..=STAIR_HALF_BLOCKS {
                let (i, k) = turn(n + step, across);
                column(i, k, -step - 1, &mut out);
            }
        }
    }
    out
}

/// White ring on the deck around the collection zone, drawn with the rocket's machine.
pub(super) fn pad_markings(x: Xform, pal: &Palette, out: &mut Vec<Visual>) {
    let r = EXTRACTION_RADIUS_M;
    let half_len = PI * r / RING_SEGMENTS as f32 * 1.08;
    for k in 0..RING_SEGMENTS {
        let angle = k as f32 * std::f32::consts::TAU / RING_SEGMENTS as f32;
        let turn = Quat::from_rotation_y(angle);
        let center = turn * Vec3::new(0.0, 0.007, r);
        out.push(Visual { obb: turned(x, center, Vec3::new(half_len, 0.005, RING_WIDTH_M * 0.5), turn), material: pal.light, block: 0.0 });
    }
    out.push(Visual { obb: x.obb(PLANET_PROJECTOR_LOCAL + Vec3::new(-0.18, BLOCK_M, -0.18), PLANET_PROJECTOR_LOCAL + Vec3::new(0.18, BLOCK_M + 0.02, 0.18)), material: pal.glow, block: 0.0 });
}

/// Level crater around the pad, in world voxels. Distances along the floor are arcs on the
/// floor sphere, so the floor and the wall follow the moon's curvature.
pub(super) struct Crater {
    center: Vec3,
    /// Outward unit vector through the pad.
    axis: Vec3,
    floor_r: f32,
    floor_arc: f32,
    /// Arc distance where the wall stops cutting.
    outer_arc: f32,
}

impl Crater {
    pub(super) fn new(x: Xform, world: &World) -> Self {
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

    /// Height of `p` (world voxels) over the floor, metres.
    fn height_m(&self, p: Vec3, scale: f32) -> f32 {
        ((p - self.center).length() - self.floor_r) / scale
    }
}

/// Removes natural matter above the crater surface. Buildings are left in place; nothing is
/// woken, the carved slopes stay as cut until something disturbs them.
pub(super) fn carve_crater(crater: &Crater, world: &mut World) {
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

/// Draws boxes in a frame of local metres raised by `lift` world voxels.
struct Painter<'a> {
    x: Xform,
    lift: Vec3,
    out: &'a mut Vec<Visual>,
    cells: BTreeMap<(i32, i32, i32), MaterialId>,
    model_scale: Vec3,
}

impl Painter<'_> {
    fn cuboid(&mut self, center: Vec3, half: Vec3, turn: Quat, material: MaterialId) {
        let cell = vi_core::units::WORLD_VOXEL_SIZE_M;
        let reach = (turn * Vec3::X * half.x).abs()
            + (turn * Vec3::Y * half.y).abs()
            + (turn * Vec3::Z * half.z).abs();
        let lo = ((center - reach) * self.model_scale / cell).floor().as_ivec3();
        let hi = ((center + reach) * self.model_scale / cell).floor().as_ivec3();
        let inverse = turn.inverse();
        // Include thin details and tilted shapes when they intersect a model cell.
        let padding = ((inverse * Vec3::X).abs() / self.model_scale.x + (inverse * Vec3::Y).abs() / self.model_scale.y
            + (inverse * Vec3::Z).abs() / self.model_scale.z) * (cell * 0.5 - 1e-5);
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                for z in lo.z..=hi.z {
                    let point = (Vec3::new(x as f32, y as f32, z as f32) + Vec3::splat(0.5)) * cell;
                    if (inverse * (point / self.model_scale - center)).abs().cmple(half + padding).all() {
                        self.cells.insert((y, x, z), material);
                    }
                }
            }
        }
    }

    /// Merge adjacent same-material cells into boxes on the model grid.
    fn finish(self) {
        let cell = vi_core::units::WORLD_VOXEL_SIZE_M;
        let mut cells = self.cells;
        while let Some((&(y, x, z), &material)) = cells.first_key_value() {
            let mut end_z = z + 1;
            while cells.get(&(y, x, end_z)) == Some(&material) { end_z += 1; }
            let mut end_x = x + 1;
            while (z..end_z).all(|nz| cells.get(&(y, end_x, nz)) == Some(&material)) { end_x += 1; }
            let mut end_y = y + 1;
            while (x..end_x).all(|nx| (z..end_z).all(|nz| cells.get(&(end_y, nx, nz)) == Some(&material))) { end_y += 1; }
            for ny in y..end_y {
                for nx in x..end_x {
                    for nz in z..end_z { cells.remove(&(ny, nx, nz)); }
                }
            }
            let min = Vec3::new(x as f32, y as f32, z as f32) * cell;
            let max = Vec3::new(end_x as f32, end_y as f32, end_z as f32) * cell;
            let mut obb = self.x.obb(min, max);
            obb.center += self.lift;
            self.out.push(Visual { obb, material, block: cell * self.x.scale });
        }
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

    /// Upright drum built from grid-aligned strips with a stepped circular outline.
    fn drum(&mut self, apothem: f32, y0: f32, y1: f32, material: MaterialId) {
        const CELL: f32 = 0.1;
        let radius = (apothem / CELL).round().max(1.0) as i32;
        for column in -radius..radius {
            let cx = (column as f32 + 0.5) * CELL;
            let depth = ((radius as f32 * radius as f32 - (column as f32 + 0.5).powi(2))
                .sqrt().ceil() as i32).max(1);
            self.cuboid(
                Vec3::new(cx, (y0 + y1) * 0.5, 0.0),
                Vec3::new(CELL * 0.5, (y1 - y0) * 0.5, depth as f32 * CELL),
                Quat::IDENTITY,
                material,
            );
        }
    }

    /// Bar from `a` to `b` with a square section of half side `r`.
    fn strut(&mut self, a: Vec3, b: Vec3, r: f32, turn: Quat, material: MaterialId) {
        let d = turn * (b - a);
        let along = Quat::from_rotation_arc(Vec3::Y, d.normalize());
        self.cuboid(turn * (a + b) * 0.5, Vec3::new(r, d.length() * 0.5, r), along, material);
    }
}

#[cfg(test)]
mod voxel_model_tests {
    use super::*;

    #[test]
    fn enlarged_collision_covers_the_nose_and_landing_legs() {
        let world = vi_world::test_util::small_world(32);
        let machines = super::super::MachineSystem::new(world.materials()).unwrap();
        for rotation in [Quat::IDENTITY, Quat::from_rotation_z(0.4)] {
            let x = Xform { origin: Vec3::splat(100.5), rotation, scale: 10.0 };
            let hull: HashSet<_> = hull_cells(x, &machines.palette).into_iter().collect();
            // The previous approximation ended at 5.25 m and omitted the diagonal feet.
            for point in [Vec3::new(0.0, 6.5, 0.0), Vec3::new(1.4, 0.05, 1.4), Vec3::new(1.3, 3.0, 0.0)] {
                let cell = x.to_world(point).floor().as_ivec3();
                assert!(hull.contains(&cell), "missing collision at {point:?}, rotation {rotation:?}");
            }
            assert!(!hull.contains(&x.to_world(Vec3::new(3.0, 3.0, 0.0)).floor().as_ivec3()));
        }
    }

    #[test]
    fn adjacent_cells_are_merged_without_crossing_materials() {
        let x = Xform { origin: Vec3::ZERO, rotation: Quat::IDENTITY, scale: 10.0 };
        let mut visuals = Vec::new();
        let mut painter = Painter { x, lift: Vec3::ZERO, out: &mut visuals, cells: BTreeMap::new(), model_scale: Vec3::ONE };
        for y in 0..2 { for x in 0..2 { for z in 0..2 { painter.cells.insert((y, x, z), 1); } } }
        painter.cells.insert((0, 2, 0), 2);
        painter.finish();
        assert_eq!(visuals.len(), 2);
        assert_eq!(visuals[0].obb.half_extents, Vec3::ONE);
        assert_eq!(visuals[0].material, 1);
        assert_eq!(visuals[1].material, 2);
    }

    #[test]
    fn tilted_details_are_rasterized_to_one_model_grid() {
        let rotation = Quat::from_rotation_z(0.37) * Quat::from_rotation_y(0.61);
        let x = Xform { origin: Vec3::new(13.2, 7.4, -2.1), rotation, scale: 10.0 };
        let lift = rotation * Vec3::Y * 3.7;
        let mut visuals = Vec::new();
        let mut painter = Painter { x, lift, out: &mut visuals, cells: BTreeMap::new(), model_scale: Vec3::ONE };
        painter.cuboid(Vec3::new(0.15, 0.4, 0.2), Vec3::new(0.03, 0.35, 0.03), Quat::from_rotation_x(0.8), 1);
        painter.cuboid(Vec3::new(0.15, 0.4, 0.2), Vec3::splat(0.06), Quat::IDENTITY, 2);
        painter.finish();
        assert!(!visuals.is_empty());
        let mut occupied = HashSet::new();
        for visual in visuals {
            assert!(visual.obb.rotation.dot(rotation).abs() > 0.99999);
            assert!((visual.block - 1.0).abs() < 1e-5);
            let center = rotation.inverse() * (visual.obb.center - x.origin - lift);
            let lo = center - visual.obb.half_extents;
            let hi = center + visual.obb.half_extents;
            for value in lo.to_array().into_iter().chain(hi.to_array()) {
                assert!((value - value.round()).abs() < 1e-4, "off-grid boundary {value}");
            }
            for y in lo.y.round() as i32..hi.y.round() as i32 {
                for x in lo.x.round() as i32..hi.x.round() as i32 {
                    for z in lo.z.round() as i32..hi.z.round() as i32 {
                        assert!(occupied.insert((x, y, z)));
                    }
                }
            }
        }
    }
}

/// The rocket itself, for the current tick plus `alpha` of the next.
pub(super) fn rocket_visuals(x: Xform, rocket: &Rocket, tick: u64, alpha: f32, pal: &Palette, out: &mut Vec<Visual>) {
    let t = rocket.elapsed_s(tick, alpha);
    let Some(altitude) = rocket.altitude_m(t) else { return };
    let up = x.rotation * Vec3::Y;
    let mut p = Painter { x, lift: up * (altitude * x.scale), out, cells: BTreeMap::new(), model_scale: MODEL_SCALE };
    let doors = rocket.doors(t);
    let lit = rocket.hologram(t) > 0.5;

    // Engine bell, skirt and stepped body with its blue band.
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
    let tip = 4.5 - 0.07;
    p.cuboid(Vec3::Y * ((NOSE_TOP_M + 0.1 + tip) * 0.5), Vec3::new(0.015, (tip - NOSE_TOP_M - 0.1) * 0.5, 0.015), Quat::IDENTITY, pal.light);
    p.cuboid(Vec3::Y * (tip + 0.035), Vec3::splat(0.035), Quat::IDENTITY, if lit { pal.glow } else { pal.dark });

    // Porthole over the front bay, ladder beside it.
    p.cuboid(Vec3::new(0.0, 1.9, BODY_R + 0.01), Vec3::new(0.25, 0.25, 0.03), Quat::IDENTITY, pal.light);
    p.cuboid(Vec3::new(0.0, 1.9, BODY_R + 0.04), Vec3::new(0.18, 0.18, 0.025), Quat::IDENTITY, pal.glass);
    let ladder = Quat::IDENTITY;
    for side in [-0.09, 0.09] {
        p.cuboid(ladder * Vec3::new(side + 0.42, 1.35, BODY_R + 0.04), Vec3::new(0.012, 0.5, 0.012), ladder, pal.stripe);
    }
    for k in 0..6 {
        p.cuboid(ladder * Vec3::new(0.42, 0.95 + k as f32 * 0.16, BODY_R + 0.04), Vec3::new(0.09, 0.01, 0.01), ladder, pal.stripe);
    }

    // Service panels, vents and status lights on the four sides of the enlarged hull.
    for k in 0..4 {
        let turn = Quat::from_rotation_y(k as f32 * PI * 0.5);
        let at = |v: Vec3| turn * v;
        for side in [-1.0, 1.0] {
            let x = side * 0.42;
            p.cuboid(at(Vec3::new(x, 2.22, BODY_R + 0.025)), Vec3::new(0.10, 0.18, 0.025), turn, pal.dark);
            for row in 0..3 {
                p.cuboid(at(Vec3::new(x, 2.12 + row as f32 * 0.10, BODY_R + 0.055)), Vec3::new(0.07, 0.015, 0.015), turn, pal.light);
            }
            p.cuboid(at(Vec3::new(x, 1.48, BODY_R + 0.035)), Vec3::new(0.06, 0.06, 0.03), turn, pal.glow);
        }
        if k != 0 {
            p.cuboid(at(Vec3::new(0.0, 1.88, BODY_R + 0.02)), Vec3::new(0.20, 0.23, 0.025), turn, pal.dark);
            p.cuboid(at(Vec3::new(0.0, 1.88, BODY_R + 0.05)), Vec3::new(0.13, 0.15, 0.02), turn, pal.glass);
        }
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
    p.finish();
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
