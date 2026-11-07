//! Cargo rocket on its launch pad: the only buyer of what the moon gives up.
//!
//! The launch pad collects flying cargo through its three square intakes. Cargo leaves the
//! moon at lift-off and is paid on touchdown; the next quota opens after the return.
//!
use std::collections::{BTreeMap, HashSet};
use std::f32::consts::PI;

use glam::{IVec3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use vi_core::{MaterialId, MaterialRegistry, AIR};
use vi_moon::{Cargo, MassProfile};
use vi_world::World;

// The rocket and its pad keep their own 0.5 m lattice, independent of the rail cell size.
use super::{obb_cells, Obb, Palette, Visual, Xform, PAD_PLATFORM_M, PLATFORM_HEIGHT_M, TICK_HZ};
use crate::progression::Reward;

/// Scale of the rocket and deck models relative to their glTF sources. Both share it: the
/// boosters' outer edges stand on the edge of the deck's marked circle.
pub const LAUNCH_MODEL_SCALE: f32 = 1.0;
/// Rocket model tip above its feet, metres, rounded up to the voxel grid (16.1 m in the source).
pub const ROCKET_HEIGHT_M: f32 = 16.1;
/// Half the rocket's footprint, metres: the outer edge of the boosters (3.77 m in the source).
pub const ROCKET_HALF_M: f32 = 3.8;
/// Deck plate above the deck model's base, metres (2.8 m in the source).
pub const DECK_HEIGHT_M: f32 = 2.8 * LAUNCH_MODEL_SCALE;
pub(super) const DECK_COLLIDER_TOP_M: f32 = 2.799;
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
    /// The player is still arriving in the starting capsule.
    Arrival,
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
    /// Loose (sand) form of the required resource; the quota is always counted in it.
    pub material: MaterialId,
    /// Compressed form, if the resource has one.
    pub dense_material: Option<MaterialId>,
    /// Loose-equivalent voxels aboard: `loose + 3 * dense`.
    pub loaded: u32,
    /// Loose voxels aboard.
    pub loose: u32,
    /// Compressed voxels aboard; each counts as three loose voxels and weighs the same.
    pub dense: u32,
    /// Required loose-equivalent voxels.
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

    pub(super) fn finish_descent(&mut self, tick: u64) {
        if self.phase == RocketPhase::Arrival {
            self.enter(RocketPhase::Loading, tick);
        }
    }

    pub(super) fn openness_at(&self, tick: u64, alpha: f32) -> f32 {
        let time = self.elapsed_s(tick, alpha);
        match self.phase {
            RocketPhase::Loading => 1.0,
            RocketPhase::Closing => 1.0 - (time / CLOSING_S).min(1.0),
            RocketPhase::Opening => (time / OPENING_S).min(1.0),
            _ => 0.0,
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
            RocketPhase::Flight | RocketPhase::Arrival => 0.0,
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
            RocketPhase::Loading | RocketPhase::Arrival => t,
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
            requirements: requirements.iter().map(|(&material, &required)| {
                let dense_material = (compressed[material as usize] != AIR).then_some(compressed[material as usize]);
                QuotaRequirement {
                    material,
                    dense_material,
                    loaded: self.loaded_equivalent(material, compressed),
                    loose: self.contents.get(&material).copied().unwrap_or(0),
                    dense: dense_material.map_or(0, |id| self.contents.get(&id).copied().unwrap_or(0)),
                    required,
                }
            }).collect(),
            offers: offers.to_vec(),
            selected_offers: selected_offers.to_vec(),
            offer_labels: Vec::new(),
            selection_preview: Vec::new(),
        }
    }

    /// One machine tick after the pad intake and inventory have delivered cargo.
    /// Returns credits paid on touchdown.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        world: &mut World,
        tick: u64,
        origin: Vec3,
        requirements: &BTreeMap<MaterialId, u32>,
        compressed: &[MaterialId; 256],
        offers: &[Reward],
        selected_offers: &[usize],
    ) -> f64 {
        let t = self.elapsed_s(tick, 0.0);
        match self.phase {
            RocketPhase::Loading => {
                let quota_met = requirements.iter().all(|(material, required)| self.loaded_equivalent(*material, compressed) >= *required);
                let choices_needed = offers.len().min(1);
                let choices_done = selected_offers.len() >= choices_needed;
                if quota_met && choices_done {
                    self.enter(RocketPhase::Closing, tick);
                }
            }
            RocketPhase::Closing if t >= CLOSING_S => self.enter(RocketPhase::Countdown, tick),
            RocketPhase::Countdown if t >= COUNTDOWN_S => {
                if self.mass_kg > 0.0 {
                    world.body_mut().ship(Cargo { position: origin, mass_kg: self.mass_kg }, Vec3::ZERO);
                }
                self.payment = self.value;
                self.unload();
                self.enter(RocketPhase::Flight, tick);
            }
            RocketPhase::Flight if t >= FLIGHT_S => {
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

}

/// Box collider fitted to a model, in the model's own metres: centre, half extents and a
/// turn about the x axis (radians, used by the ramp).
#[derive(Clone, Copy)]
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

/// Bounds measured in launch_pad.glb, in source metres.
const fn bounds(lo: [f32; 3], hi: [f32; 3]) -> ModelBox {
    model_box(
        [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5],
        [(hi[0] - lo[0]) * 0.5, (hi[1] - lo[1]) * 0.5, (hi[2] - lo[2]) * 0.5],
    )
}

const PAD_DETAILS: &[ModelBox] = &[
    // Antenna pedestal, shaft and head.
    bounds([-8.81, 4.101, -2.13], [-6.3, 4.784, 0.353]),
    bounds([-7.947, 4.133, -1.633], [-6.486, 7.778, -0.176]),
    bounds([-7.744, 7.778, -1.43], [-6.689, 10.935, -0.379]),
    // Equipment cluster and pipes on the deck.
    bounds([-6.858, 2.701, -5.088], [-4.657, 3.385, -2.4]),
    bounds([-6.572, 3.385, -4.453], [-5.173, 3.905, -3.054]),
    bounds([-6.513, 3.385, -6.404], [-5.114, 3.905, -5.006]),
    bounds([-6.377, 3.905, -4.335], [-5.402, 5.663, -3.437]),
    bounds([-6.315, 3.905, -5.989], [-5.341, 5.663, -5.09]),
    bounds([-6.445, 5.142, -5.298], [-5.273, 5.858, -4.127]),
    bounds([-7.946, 2.766, -6.957], [-3.319, 3.743, -6.687]),
    bounds([-5.65, 2.766, 1.122], [-5.289, 3.775, 7.872]),
    bounds([-4.928, 2.734, 6.247], [-3.471, 3.775, 7.776]),
    bounds([0.231, 2.701, -7.146], [6.626, 3.678, -4.991]),
    bounds([8.296, 0.0, -5.291], [9.759, 3.092, -2.194]),
    // Crane column, arm and suspended head.
    bounds([5.611, 2.799, 2.437], [7.643, 8.904, 4.732]),
    bounds([2.572, 7.705, 2.616], [5.611, 8.682, 3.213]),
    bounds([2.556, 7.705, 3.391], [5.575, 8.727, 4.325]),
    bounds([1.53, 7.306, 2.606], [2.314, 8.216, 3.957]),
    // Ramp landing and sloping surface, fitted separately so there is no vertical lip.
    bounds([1.971, 2.601, 6.177], [3.971, 2.701, 6.944]),
    ModelBox { center: [2.971, 1.310, 8.841], half: [1.0, 0.05, 2.351], tilt: 0.612 },
];

/// Openings cut into launch_pad.glb, in the source model's metres. The same volumes
/// split the model-fitted colliders so the recess is not blocked by an invisible wall.
const PAD_CUTOUTS: [(Vec3, Vec3); 4] = [
    (Vec3::new(-10.2, 0.45, -2.05), Vec3::new(-7.40, 2.75, 0.25)),
    (Vec3::new(7.20, 0.45, -2.05), Vec3::new(10.8, 2.75, 0.25)),
    (Vec3::new(-0.70, 0.45, -10.0), Vec3::new(1.60, 2.75, -6.90)),
    (Vec3::new(-2.50, 0.45, 7.22), Vec3::new(-0.20, 2.75, 10.8)),
];

fn cut_pad_box(part: ModelBox) -> Vec<ModelBox> {
    if part.tilt != 0.0 { return vec![part]; }
    let mut pieces = vec![(Vec3::from(part.center) - Vec3::from(part.half), Vec3::from(part.center) + Vec3::from(part.half))];
    for (cut_min, cut_max) in PAD_CUTOUTS {
        let mut next = Vec::new();
        for (lo, hi) in pieces {
            let a = lo.max(cut_min);
            let b = hi.min(cut_max);
            if !a.cmplt(b).all() { next.push((lo, hi)); continue; }
            for (min, max) in [
                (lo, Vec3::new(a.x, hi.y, hi.z)),
                (Vec3::new(b.x, lo.y, lo.z), hi),
                (Vec3::new(a.x, lo.y, lo.z), Vec3::new(b.x, a.y, hi.z)),
                (Vec3::new(a.x, b.y, lo.z), Vec3::new(b.x, hi.y, hi.z)),
                (Vec3::new(a.x, a.y, lo.z), Vec3::new(b.x, b.y, a.z)),
                (Vec3::new(a.x, a.y, b.z), Vec3::new(b.x, b.y, hi.z)),
            ] { if min.cmplt(max).all() { next.push((min, max)); } }
        }
        pieces = next;
    }
    pieces.into_iter().map(|(lo, hi)| bounds(lo.to_array(), hi.to_array())).collect()
}

/// Outline of the deck's top face (x, z), with the bevels split at their corners.
const PAD_OUTLINE: &[(f32, f32)] = &[
    (-8.146, -4.456), (-8.069, -6.994), (-8.001, -7.089), (-5.548, -7.471),
    (6.699, -7.622), (6.795, -7.554), (8.263, -4.416), (7.817, 7.096),
    (7.750, 7.159), (-3.117, 7.970), (-5.593, 8.026), (-5.656, 7.959),
];

/// Box strips follow the irregular outline instead of blocking air at the corners.
fn pad_deck_boxes() -> impl Iterator<Item = ModelBox> {
    let low = -7.622;
    let high = 8.026;
    let count = 64;
    let width = (high - low) / count as f32;
    (0..count).map(move |i| {
        let z0 = low + i as f32 * width;
        let z1 = z0 + width;
        let z = (z0 + z1) * 0.5;
        let mut left = f32::INFINITY;
        let mut right = f32::NEG_INFINITY;
        for (&(ax, az), &(bx, bz)) in PAD_OUTLINE.iter().zip(PAD_OUTLINE.iter().cycle().skip(1)) {
            if az.min(bz) <= z && z < az.max(bz) {
                let x = ax + (bx - ax) * ((z - az) / (bz - az));
                left = left.min(x);
                right = right.max(x);
            }
        }
        bounds([left, 0.0, z0], [right, DECK_COLLIDER_TOP_M, z1])
    })
}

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

/// Stacked hull sections follow the capsule's broad base and tapered roof.
pub(super) fn capsule_colliders(x: Xform) -> Vec<Obb> {
    let boxes = [
        bounds([-1.30, 0.0, -1.50], [1.30, 0.70, 1.50]),
        bounds([-1.14, 0.70, -1.22], [1.14, 1.75, 1.00]),
        bounds([-0.85, 1.75, -1.06], [0.85, 2.55, 0.70]),
        bounds([-0.56, 2.55, -0.60], [0.56, 2.78, 0.40]),
    ];
    model_obbs(x, &boxes, Vec3::ZERO)
}

/// Box colliders of the deck model in the pad foundation's frame.
pub(super) fn pad_colliders(x: Xform) -> Vec<Obb> {
    static BOXES: std::sync::OnceLock<Vec<ModelBox>> = std::sync::OnceLock::new();
    let boxes = BOXES.get_or_init(|| pad_deck_boxes().chain(PAD_DETAILS.iter().copied()).flat_map(cut_pad_box).collect());
    model_obbs(x, boxes, PAD_MODEL_OFFSET_M)
}

/// Cells the rocket owns: those of its box colliders. They carry no voxels.
pub(super) fn ship_hull_cells(x: Xform, capsule: bool) -> Vec<IVec3> {
    let mut cells = HashSet::new();
    for obb in if capsule { capsule_colliders(x) } else { rocket_colliders(x) } {
        cells.extend(obb_cells(&obb));
    }
    let mut cells: Vec<IVec3> = cells.into_iter().collect();
    cells.sort_by_key(|c| (c.y, c.z, c.x));
    cells
}

/// Intake centres and outward directions in the rocket frame, metres. The fourth intake
/// sits to the left of the ramp. The same positions drive visuals, collection and navigation.
pub(super) const PAD_INTAKES: [(Vec3, Vec3); 4] = [
    (Vec3::new(-8.1, -1.2, 0.0), Vec3::NEG_X),
    (Vec3::new(7.1, -1.2, 0.0), Vec3::X),
    (Vec3::new(0.0, -1.2, -6.3), Vec3::NEG_Z),
    (Vec3::new(-1.8, -1.2, 8.4), Vec3::Z),
];
pub(super) const INTAKE_NEAR: f32 = -0.2;
pub(super) const INTAKE_FAR: f32 = 3.0;
pub(super) fn intake_half_width(depth: f32) -> f32 { 1.1 + depth.max(0.0) * 0.35 }

pub(super) fn receiver_near(x: Xform, from: Vec3) -> Vec3 {
    PAD_INTAKES.map(|(center, _)| x.to_world(center))
        .into_iter().min_by(|a, b| a.distance_squared(from).total_cmp(&b.distance_squared(from))).unwrap()
}

/// The visible square rims sit on the pad, independent of the rocket's flight phase.
pub(super) fn intake_visuals(x: Xform, pal: &Palette, out: &mut Vec<Visual>) {
    for (center, outward) in PAD_INTAKES {
        let side = Vec3::Y.cross(outward);
        let rotation = Quat::from_mat3(&glam::Mat3::from_cols(side, Vec3::Y, outward));
        let frame = Xform { origin: x.to_world(center), rotation: x.rotation * rotation, scale: x.scale };
        let mut add = |lo, hi, material| out.push(Visual { obb: frame.obb(lo, hi), material, block: 0.0 });
        // Dark back and deep rim make the opening read as a recessed funnel.
        add(Vec3::new(-1.1, -1.1, -0.22), Vec3::new(1.1, 1.1, -0.16), pal.dark);
        for sign in [-1.0, 1.0] {
            add(Vec3::new(sign * 1.0 - 0.1, -1.1, -0.16), Vec3::new(sign * 1.0 + 0.1, 1.1, 0.48), pal.frame);
            add(Vec3::new(-0.9, sign * 1.0 - 0.1, -0.16), Vec3::new(0.9, sign * 1.0 + 0.1, 0.48), pal.frame);
        }
    }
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
            let hull: HashSet<_> = ship_hull_cells(x, false).into_iter().collect();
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
    fn pad_colliders_follow_the_deck_ramp_and_protrusions() {
        let x = Xform { origin: Vec3::splat(100.0), rotation: Quat::from_rotation_z(0.31), scale: 10.0 };
        let boxes = pad_colliders(x);
        let blocked = |model_point: Vec3| {
            let point = x.to_world(model_point + PAD_MODEL_OFFSET_M);
            boxes.iter().any(|b| {
                let local = b.rotation.inverse() * (point - b.center);
                local.abs().cmple(b.half_extents).all()
            })
        };
        assert!(blocked(Vec3::new(0.0, 2.798, 0.0)));
        assert!(!blocked(Vec3::new(0.0, 2.810, 0.0)));
        assert!(!blocked(Vec3::new(7.9, 2.7, -7.5)), "bevel corner is open");
        assert!(blocked(Vec3::new(2.97, 1.32, 8.87)), "ramp surface");
        assert!(!blocked(Vec3::new(2.97, 1.44, 8.87)), "air above the ramp");
        assert!(blocked(Vec3::new(-7.2, 9.5, -0.9)), "antenna head");
        assert!(!blocked(Vec3::new(3.5, 6.0, 2.9)), "air below the crane arm");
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
pub(super) fn rocket_visuals(x: Xform, rocket: &Rocket, tick: u64, alpha: f32, capsule: bool, pal: &Palette, out: &mut Vec<Visual>) {
    let t = rocket.elapsed_s(tick, alpha);
    let Some(altitude) = rocket.altitude_m(t) else { return };
    let flame = rocket.flame_m(t);
    if flame <= 0.0 {
        return;
    }
    let up = x.rotation * Vec3::Y;
    let mut p = Painter { x, lift: up * (altitude * x.scale), out, cells: BTreeMap::new(), model_scale: Vec3::ONE };
    let engines: &[(f32, f32)] = if capsule { &[(0.0, 0.65)] } else { &ENGINES };
    for &(cx, radius) in engines {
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
