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

/// Pad slab under its top plane, metres. Air under the slab is filled down to
/// [`PAD_FOOTING_M`], so the pad stands on uneven ground.
const PAD_THICKNESS_M: f32 = 0.3;
const PAD_FOOTING_M: f32 = 3.0;
/// Rock and loose matter over the pad are cleared to this height, metres.
const PAD_CLEARANCE_M: f32 = 5.5;
/// The smooth pad top sits this far over the pad plane and hides the voxel staircase of a
/// pad tilted against the lattice, metres.
const PAD_SKIN_M: f32 = 0.01;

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
/// How far the bay doors swing up when open, radians.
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
}

/// Fixed cells of a rocket.
pub(super) struct RocketLayout {
    /// Cells in front of the bays, taken while loading.
    intake: CellSet,
    /// Bay mouths, world voxels: grains flying near one are pulled in.
    mouths: Vec<Vec3>,
    /// Hull cells; air while the rocket is away.
    hull: Vec<IVec3>,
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

    fn load(&mut self, materials: &MaterialRegistry, voxel_m3: f64, material: MaterialId) {
        let m = materials.get(material);
        *self.contents.entry(material).or_insert(0) += 1;
        self.mass_kg += MassProfile::kg(voxel_m3, m.density);
        self.value += m.price as f64;
    }

    fn unload(&mut self) {
        self.contents.clear();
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
                        self.load(&materials, voxel_m3, m);
                    }
                }
                // Flying grains are cargo already, outside the voxel ledger.
                for &mouth in &layout.mouths {
                    for m in world.catch_grains(mouth, CATCH_RADIUS_M / voxel_m) {
                        self.load(&materials, voxel_m3, m);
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
                        self.load(&materials, voxel_m3, m);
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
            hull,
            |l| l.y,
        ));
        mouths.push(f.to_world(Vec3::new(0.0, (BAY_Y0 + BAY_Y1) * 0.5, BODY_R + 0.25)));
    }
    let mut hull: Vec<IVec3> = hull.iter().copied().collect();
    hull.sort_by_key(|c| (c.y, c.z, c.x));
    RocketLayout { intake: CellSet::new(intake), mouths, hull }
}

/// Writes the launch pad into the planet: an indestructible slab whose top plane is the
/// rocket's base at `x.origin`, footing down to the ground, and clear air above it.
pub(super) fn build_pad(x: Xform, world: &mut World, pad: MaterialId) {
    let r = PAD_RADIUS_M;
    let obb = x.obb(Vec3::new(-r, -PAD_FOOTING_M, -r), Vec3::new(r, PAD_CLEARANCE_M, r));
    let materials = world.materials().clone();
    for c in obb_cells(&obb) {
        let l = x.to_local(c.as_vec3() + Vec3::splat(0.5));
        if l.x * l.x + l.z * l.z > r * r {
            continue;
        }
        let m = world.get(c);
        if l.y >= 0.0 {
            if m != AIR && !materials.is_machine(m) {
                world.set(c, AIR);
            }
        } else if (l.y >= -PAD_THICKNESS_M && !materials.is_machine(m)) || m == AIR {
            world.set(c, pad);
        }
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

/// The pad's smooth top and its markings; they stay when the rocket leaves.
pub(super) fn pad_visuals(x: Xform, pal: &Palette) -> Vec<Visual> {
    let mut out = Vec::new();
    let mut p = Painter { x, lift: Vec3::ZERO, out: &mut out };
    let skin = PAD_SKIN_M;
    p.prism(Vec3::Y * ((skin - 0.25) * 0.5), Quat::IDENTITY, PAD_RADIUS_M, (skin + 0.25) * 0.5, 12, pal.pad);
    let mut ring = |radius: f32, segments: usize, width: f32, material: MaterialId| {
        let len = std::f32::consts::TAU * radius / segments as f32 * 0.52;
        for k in 0..segments {
            let a = k as f32 * std::f32::consts::TAU / segments as f32;
            let turn = Quat::from_rotation_y(a);
            p.cuboid(turn * Vec3::new(0.0, skin + 0.003, radius), Vec3::new(len, 0.004, width), turn, material);
        }
    };
    ring(PAD_RADIUS_M - 0.45, 40, 0.06, pal.stripe);
    ring(1.25, 20, 0.035, pal.light);
    // Lane edges in front of every bay: a belt between them points straight in.
    for k in 0..4 {
        let turn = Quat::from_rotation_y(k as f32 * PI * 0.5);
        for side in [-1.0, 1.0] {
            let (z0, z1) = (1.35, PAD_RADIUS_M - 0.6);
            let c = Vec3::new(side * (BLOCK_M * 0.5 + 0.03), skin + 0.003, (z0 + z1) * 0.5);
            p.cuboid(turn * c, Vec3::new(0.02, 0.004, (z1 - z0) * 0.5), turn, pal.stripe);
        }
    }
    out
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

    // Cargo bays: a dark opening in a yellow frame, a door hinged on top that swings up.
    let (w, y0, y1) = (BAY_HALF_W, BAY_Y0, BAY_Y1);
    let half_h = (y1 - y0) * 0.5;
    for k in 0..4 {
        let turn = Quat::from_rotation_y(k as f32 * PI * 0.5);
        let at = |v: Vec3| turn * v;
        p.cuboid(at(Vec3::new(0.0, y0 + half_h, BODY_R + 0.004)), Vec3::new(w, half_h, 0.008), turn, pal.dark);
        for side in [-1.0, 1.0] {
            p.cuboid(at(Vec3::new(side * (w + 0.02), y0 + half_h, BODY_R + 0.01)), Vec3::new(0.02, half_h + 0.04, 0.012), turn, pal.stripe);
        }
        for y in [y0 - 0.02, y1 + 0.02] {
            p.cuboid(at(Vec3::new(0.0, y, BODY_R + 0.01)), Vec3::new(w + 0.04, 0.02, 0.012), turn, pal.stripe);
        }
        if lit {
            p.cuboid(at(Vec3::new(0.0, y1 - 0.03, BODY_R + 0.014)), Vec3::new(w - 0.03, 0.012, 0.004), turn, pal.glow);
        }
        let hinge = Vec3::new(0.0, y1 + 0.05, BODY_R + 0.03);
        let swing = Quat::from_rotation_x(-DOOR_OPEN_RAD * doors);
        let door = hinge + swing * Vec3::new(0.0, -(half_h + 0.03), 0.0);
        p.cuboid(at(door), Vec3::new(w + 0.03, half_h + 0.03, 0.015), turn * swing, pal.light);
        p.cuboid(at(hinge), Vec3::new(w + 0.04, 0.02, 0.02), turn, pal.dark);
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
