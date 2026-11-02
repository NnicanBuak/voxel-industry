//! Cargo rocket on its launch pad: the only buyer of what the moon gives up.
//!
//! Loose matter reaches the rocket over the marked circle of the deck: belts and elevators
//! dump onto the intake at the circle's edge, matter lying on the circle is pulled up into
//! the rocket's belly, and grains blown by the vacuum or poured from the bucket are caught
//! while they fly past a mouth. Once the quota is aboard the engines light and the rocket
//! leaves for [`FLIGHT_S`] seconds. The cargo leaves the moon at lift-off; its price is paid
//! on touchdown, together with a larger quota.
//!
//! The rocket and the deck are polygon models (`rocket.glb`, `launch_pad.glb`) drawn by the
//! game; this module keeps their solid stand-in, the loading geometry and the exhaust.

use std::collections::{BTreeMap, HashSet};
use std::f32::consts::PI;

use glam::{IVec3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use vi_core::{MaterialId, MaterialRegistry, AIR};
use vi_moon::{Cargo, MassProfile};
use vi_world::World;

// The rocket and its pad keep their own 0.5 m lattice, independent of the rail cell size.
use super::{obb_cells, CellSet, Obb, Palette, Visual, Xform, PAD_PLATFORM_M, PLATFORM_HEIGHT_M, TICK_HZ};
use crate::progression::Reward;

/// Scale of the rocket and deck models relative to their glTF sources. Both share it: the
/// boosters' outer edges stand on the edge of the deck's marked circle.
pub const LAUNCH_MODEL_SCALE: f32 = 1.0;
/// Rocket model tip above its feet, metres, rounded up to the voxel grid (16.1 m in the source).
pub const ROCKET_HEIGHT_M: f32 = 16.1;
/// Half the rocket's footprint, metres: the outer edge of the boosters (3.77 m in the source).
pub const ROCKET_HALF_M: f32 = 3.8;
/// Deck plate above the deck model's base, metres (2.8 m in the source). The crater floor is
/// this far below the deck, so the model's base rests on it.
pub const DECK_HEIGHT_M: f32 = 2.8 * LAUNCH_MODEL_SCALE;
/// Where the deck model's origin lies in the pad foundation's frame, metres: the marked
/// circle (centred at (0.45, -0.9) in the source) lies under the rocket's axis and the deck
/// plate in the foundation's top plane.
pub const PAD_MODEL_OFFSET_M: Vec3 = Vec3::new(-0.45 * LAUNCH_MODEL_SCALE, PLATFORM_HEIGHT_M - DECK_HEIGHT_M, 0.9 * LAUNCH_MODEL_SCALE);
/// Half the side of the launch deck, metres: from the rocket's axis to the deck edge.
pub const PAD_RADIUS_M: f32 = PAD_PLATFORM_M * 0.5;
/// Position of the planet display's fixed projector in the rocket frame, metres.
pub const PLANET_PROJECTOR_LOCAL: Vec3 = Vec3::new(3.33, 0.0, 3.33);
/// Lift-off to touchdown, seconds.
pub const FLIGHT_S: f32 = 30.0;

/// Radius of the circular material-collection zone, metres: the circle marked on the deck
/// model (3.78 m in the source).
const EXTRACTION_RADIUS_M: f32 = 3.78 * LAUNCH_MODEL_SCALE;
/// Height above the deck searched for loose matter, metres. The search reaches down to the
/// crater floor as well: the deck carries no voxels, so matter on the circle falls there.
const EXTRACTION_HEIGHT_M: f32 = 5.5;
/// Loose voxels moved into the rocket's receivers per machine tick.
const EXTRACTION_PER_TICK: usize = 16;
/// Speed of the visible stream into a rocket receiver, metres per second.
const EXTRACTION_SPEED_M_S: f32 = 2.5;
/// Crater floor depth below the deck, metres: the deck model and the foundation's legs stand
/// on it. The floor is a sphere about the moon's centre, so it is level for gravity
/// everywhere instead of a plane that would climb the curvature away from the pad.
pub(crate) const CRATER_DEPTH_M: f32 = DECK_HEIGHT_M;
/// Arc radius of the level crater floor, metres; it leaves room around the deck.
const CRATER_FLOOR_RADIUS_M: f32 = 16.7 * LAUNCH_MODEL_SCALE;
/// Rise of the crater wall per metre outward. Gentler than one voxel up per voxel across,
/// so no exposed wall grain has a free cell diagonally below it and the slope does not slide.
const CRATER_WALL_SLOPE: f32 = 0.4;
/// Relief above the deck level that the wall still cuts through at its outer edge, metres.
const CRATER_RELIEF_M: f32 = 2.0;

/// Where the four feeds meet the circle, metres from the axis: a belt pointing at the rocket
/// ends here, its front edge at the circle's rim. Feeds face the rocket's four sides.
const FEED_R_M: f32 = 3.7 * LAUNCH_MODEL_SCALE;
/// Intake at each feed, metres: half width, top, and how far it reaches out from the rim. It
/// covers the last block of a belt that points at the rocket.
const INTAKE_HALF_W: f32 = 0.45;
const INTAKE_TOP_M: f32 = 1.1;
const INTAKE_REACH_M: f32 = 0.6;
/// Height of a feed's mouth over the deck, metres.
const MOUTH_Y_M: f32 = 0.6;
/// Grains in flight within this distance of a mouth are pulled in, metres.
const CATCH_RADIUS_M: f32 = 0.7;
/// The four receivers cargo flies into sit under the rocket's body (3.3 m up), this far
/// from its axis along each side, metres.
const RECEIVER_Y_M: f32 = 3.3 * LAUNCH_MODEL_SCALE;
const RECEIVER_R_M: f32 = 0.75 * LAUNCH_MODEL_SCALE;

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
/// Engine nozzles of the rocket model in its frame, metres: offset along local x and exit
/// radius (core engine, then the two boosters').
const ENGINES: [(f32, f32); 3] = [(0.0, 1.0), (-2.42, 0.87), (2.42, 0.87)];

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

    /// Height over the pad at the current tick plus `alpha` of the next, metres; `None`
    /// while out of sight.
    pub(super) fn altitude_at(&self, tick: u64, alpha: f32) -> Option<f32> {
        self.altitude_m(self.elapsed_s(tick, alpha))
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
            RocketPhase::Countdown => (0.4 + 0.7 * (t / COUNTDOWN_S)) * flicker,
            RocketPhase::Flight if self.altitude_m(t).is_some() => 3.2 * flicker,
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
                        world.set(c, AIR);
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

/// Box collider fitted to a model, in the model's own metres: centre, half extents and a
/// turn about the x axis (radians, used by the ramp).
struct ModelBox {
    center: [f32; 3],
    half: [f32; 3],
    tilt: f32,
}

const fn model_box(center: [f32; 3], half: [f32; 3]) -> ModelBox {
    ModelBox { center, half, tilt: 0.0 }
}

/// Rocket model in the model's own metres, feet at y = 0 and the core on the axis. The core,
/// each booster and the nose are separate boxes: the boosters stand 1.3 m clear of the core.
const ROCKET_BOXES: [ModelBox; 10] = [
    model_box([0.0, 1.0, 0.0], [1.0, 1.0, 1.0]),
    model_box([0.0, 8.0, 0.0], [1.3, 6.0, 1.3]),
    model_box([0.0, 14.5, 0.0], [1.1, 0.5, 1.1]),
    model_box([0.0, 15.55, 0.0], [0.6, 0.55, 0.6]),
    model_box([-2.42, 1.0, 0.0], [0.85, 1.0, 0.85]),
    model_box([-2.42, 6.5, 0.0], [0.95, 4.5, 0.95]),
    model_box([-2.42, 11.75, 0.0], [0.5, 0.75, 0.5]),
    model_box([2.42, 1.0, 0.0], [0.85, 1.0, 0.85]),
    model_box([2.42, 6.5, 0.0], [0.95, 4.5, 0.95]),
    model_box([2.42, 11.75, 0.0], [0.5, 0.75, 0.5]),
];

/// Deck model in the model's own metres: the deck plate, then every part standing out of it
/// by more than a metre, then the ramp, which runs down to the ground along +z.
const PAD_BOXES: [ModelBox; 8] = [
    model_box([0.0, 1.4, -0.25], [8.2, 1.4, 8.35]),
    model_box([-5.8, 4.3, -4.7], [0.8, 1.5, 1.1]),
    model_box([-7.5, 3.75, -0.9], [1.0, 0.95, 1.3]),
    model_box([-7.2, 7.8, -0.9], [0.6, 3.1, 0.8]),
    model_box([6.63, 5.11, 3.68], [0.75, 2.6, 0.8]),
    model_box([4.59, 8.11, 3.58], [3.06, 0.8, 1.14]),
    ModelBox { center: [2.97, 1.3, 8.5], half: [1.0, 0.15, 2.7], tilt: 0.546 },
    // Cabin on the far deck edge.
    model_box([-1.25, 3.45, -7.7], [1.25, 0.65, 1.1]),
];

/// Boxes of a model as oriented boxes: model metres are scaled and moved by `offset` (metres,
/// in the machine's frame) and then placed by `x`.
fn model_obbs(x: Xform, boxes: &[ModelBox], offset: Vec3) -> Vec<Obb> {
    boxes.iter().map(|b| Obb {
        center: x.to_world(Vec3::from(b.center) * LAUNCH_MODEL_SCALE + offset),
        half_extents: Vec3::from(b.half) * LAUNCH_MODEL_SCALE * x.scale,
        rotation: x.rotation * Quat::from_rotation_x(b.tilt),
    }).collect()
}

/// Box colliders of the rocket in the rocket's frame.
pub(super) fn rocket_colliders(x: Xform) -> Vec<Obb> {
    model_obbs(x, &ROCKET_BOXES, Vec3::ZERO)
}

/// Box colliders of the deck model in the pad foundation's frame.
pub(super) fn pad_colliders(x: Xform) -> Vec<Obb> {
    model_obbs(x, &PAD_BOXES, PAD_MODEL_OFFSET_M)
}

/// Cells the rocket owns: those of its box colliders. They carry no voxels.
pub(super) fn hull_cells(x: Xform) -> Vec<IVec3> {
    let mut cells = HashSet::new();
    for obb in rocket_colliders(x) {
        cells.extend(obb_cells(&obb));
    }
    let mut cells: Vec<IVec3> = cells.into_iter().collect();
    cells.sort_by_key(|c| (c.y, c.z, c.x));
    cells
}

/// Frame of the feed facing local direction `k` × 90° about up.
fn face(x: Xform, k: usize) -> Xform {
    Xform { rotation: x.rotation * Quat::from_rotation_y(k as f32 * PI * 0.5), ..x }
}

/// Where a belt cell has to stand to feed side `k`, and the way that belt runs: its front edge
/// meets the circle's rim, inside the side's intake.
pub(super) fn belt_inputs(x: Xform) -> [(Vec3, Quat); 4] {
    std::array::from_fn(|k| {
        let f = face(x, k);
        (f.to_world(Vec3::new(0.0, 0.0, FEED_R_M + 0.25)), f.rotation * Quat::from_rotation_y(PI))
    })
}

pub(super) fn layout(x: Xform, hull: &HashSet<IVec3>) -> RocketLayout {
    let mut intake = Vec::new();
    let mut mouths = Vec::new();
    for k in 0..4 {
        let f = face(x, k);
        intake.extend(f.cells(
            Vec3::new(-INTAKE_HALF_W, -DECK_HEIGHT_M, FEED_R_M - 0.3),
            Vec3::new(INTAKE_HALF_W, INTAKE_TOP_M, FEED_R_M + INTAKE_REACH_M),
            &HashSet::new(),
            |l| l.y,
        ));
        mouths.push(f.to_world(Vec3::new(0.0, MOUTH_Y_M, FEED_R_M + 0.25)));
    }
    let pickup = x
        .cells(
            Vec3::new(-EXTRACTION_RADIUS_M, -DECK_HEIGHT_M, -EXTRACTION_RADIUS_M),
            Vec3::new(EXTRACTION_RADIUS_M, EXTRACTION_HEIGHT_M, EXTRACTION_RADIUS_M),
            &HashSet::new(),
            |l| l.y,
        )
        .into_iter()
        .filter(|&c| {
            let l = x.to_local(c.as_vec3() + Vec3::splat(0.5));
            l.x * l.x + l.z * l.z <= EXTRACTION_RADIUS_M * EXTRACTION_RADIUS_M && l.y >= -DECK_HEIGHT_M
        })
        .collect();
    let receivers = std::array::from_fn(|k| face(x, k).to_world(Vec3::new(0.0, RECEIVER_Y_M, RECEIVER_R_M)));
    let mut hull: Vec<IVec3> = hull.iter().copied().collect();
    hull.sort_by_key(|c| (c.y, c.z, c.x));
    RocketLayout {
        intake: CellSet::new(intake),
        mouths,
        hull,
        extractor: ExtractorLayout { pickup: CellSet::new(pickup), receivers },
    }
}

/// Bottom-centre origin (world voxels) of the launch deck foundation, with its top plane at
/// the rocket's foot. Its legs reach down to the crater floor.
pub(super) fn pad_foundations(x: Xform) -> Vec<Vec3> {
    vec![x.to_world(Vec3::new(0.0, -PLATFORM_HEIGHT_M, 0.0))]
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

    /// Upright drum with its axis `cx` along x, built from grid-aligned strips with a stepped
    /// circular outline.
    fn column(&mut self, cx: f32, apothem: f32, y0: f32, y1: f32, material: MaterialId) {
        const CELL: f32 = 0.1;
        let radius = (apothem / CELL).round().max(1.0) as i32;
        for column in -radius..radius {
            let dx = (column as f32 + 0.5) * CELL;
            let depth = ((radius as f32 * radius as f32 - (column as f32 + 0.5).powi(2))
                .sqrt().ceil() as i32).max(1);
            self.cuboid(
                Vec3::new(cx + dx, (y0 + y1) * 0.5, 0.0),
                Vec3::new(CELL * 0.5, (y1 - y0) * 0.5, depth as f32 * CELL),
                Quat::IDENTITY,
                material,
            );
        }
    }
}

#[cfg(test)]
mod voxel_model_tests {
    use super::*;

    #[test]
    fn box_colliders_cover_the_core_boosters_bells_and_nose() {
        for rotation in [Quat::IDENTITY, Quat::from_rotation_z(0.4)] {
            let x = Xform { origin: Vec3::splat(100.5), rotation, scale: 10.0 };
            let hull: HashSet<_> = hull_cells(x).into_iter().collect();
            let cell = |point: Vec3| x.to_world(point * LAUNCH_MODEL_SCALE).floor().as_ivec3();
            for point in [
                Vec3::new(0.0, 15.6, 0.0),
                Vec3::new(0.0, 3.0, 0.0),
                Vec3::new(0.0, 0.5, 0.0),
                Vec3::new(2.42, 6.7, 0.0),
                Vec3::new(-2.42, 0.8, 0.0),
                Vec3::new(2.42, 10.0, 0.0),
            ] {
                assert!(hull.contains(&cell(point)), "missing collision at {point:?}, rotation {rotation:?}");
            }
            // The stand-in stays within the model's footprint and height.
            for &c in &hull {
                let local = x.to_local(c.as_vec3() + Vec3::splat(0.5));
                assert!(local.x.abs() <= ROCKET_HALF_M + 0.1 && local.z.abs() <= 1.3 * LAUNCH_MODEL_SCALE + 0.1, "cell outside the footprint: {local:?}");
                assert!(local.y >= -0.1 && local.y <= ROCKET_HEIGHT_M + 0.1, "cell outside the height: {local:?}");
            }
            // Free air beside the boosters, above their nose cones and in front of the core.
            for point in [Vec3::new(5.0, 5.0, 0.0), Vec3::new(2.42, 13.2, 0.0), Vec3::new(0.0, 5.0, 3.3)] {
                assert!(!hull.contains(&cell(point)), "collision in free air at {point:?}, rotation {rotation:?}");
            }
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

/// The rocket's exhaust for the current tick plus `alpha` of the next. The body itself is the
/// rocket model; the flames and the splash on the pad belong to the machine's own visuals.
pub(super) fn rocket_visuals(x: Xform, rocket: &Rocket, tick: u64, alpha: f32, pal: &Palette, out: &mut Vec<Visual>) {
    let t = rocket.elapsed_s(tick, alpha);
    let Some(altitude) = rocket.altitude_m(t) else { return };
    let flame = rocket.flame_m(t);
    if flame <= 0.0 {
        return;
    }
    let up = x.rotation * Vec3::Y;
    let mut p = Painter { x, lift: up * (altitude * x.scale), out, cells: BTreeMap::new(), model_scale: Vec3::ONE };
    for (cx, radius) in ENGINES {
        if rocket.phase == RocketPhase::Countdown {
            // A glowing splash on the pad under each nozzle.
            p.column(cx, radius * (1.0 + flame * 0.3), 0.0, 0.03 + flame * 0.1, pal.spark);
        } else {
            // Exhaust plume: a long cone-like prism with a shorter, hotter core.
            let at = |len: f32| Vec3::new(cx, -len * 0.5, 0.0);
            p.prism(at(flame), Quat::IDENTITY, radius * 0.8, flame * 0.5, 6, pal.spark);
            p.prism(at(flame * 0.6), Quat::IDENTITY, radius * 0.4, flame * 0.3, 3, pal.glow);
        }
    }
    p.finish();
}
