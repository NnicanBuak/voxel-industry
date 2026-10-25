//! Matter in motion between simulation ticks.
//!
//! The grid itself is discrete: a voxel jumps a cell per tick. Flights describe those jumps (and
//! ejecta thrown by blasts) so the renderer can draw them as cubes whose position is a function of
//! the tick counter, never of wall-clock time.

use glam::{IVec3, Vec3};
use vi_core::{MaterialId, AIR};

use crate::World;

/// Most per-tick voxel moves that get animated; the rest just appear at their destination.
pub const MAX_MOVE_FLIGHTS: usize = 65_536;
/// Cells searched above a crowded landing spot before ejecta is dropped.
const LANDING_SEARCH: i32 = 64;

/// A voxel travelling from `from` to `to` over `duration` simulation ticks.
#[derive(Clone, Copy, Debug)]
pub struct Flight {
    pub from: IVec3,
    pub to: IVec3,
    pub material: MaterialId,
    /// Ticks elapsed since launch.
    pub age: u16,
    /// Ticks the flight lasts (at least 1).
    pub duration: u16,
    /// Offset added at mid-flight, scaled by a parabola (voxels); zero for plain moves.
    pub arc: Vec3,
    /// Ejecta is not in the grid yet and is written to `to` on landing.
    pub in_transit: bool,
    /// The grid already holds the voxel at `to` (a plain move): that cell is hidden while the
    /// cube is drawn.
    pub hides_destination: bool,
}

impl World {
    /// Flights currently animating.
    pub fn flights(&self) -> &[Flight] {
        &self.flights
    }

    /// Changes whenever [`Self::flights`] changes; lets the renderer skip redundant uploads.
    pub fn flights_version(&self) -> u64 {
        self.flights_version
    }

    /// Replaces the animated flights with those of a world simulated elsewhere (the worker
    /// thread); the render-side copy never ages them itself.
    pub fn set_flights(&mut self, flights: Vec<Flight>) {
        if self.flights.is_empty() && flights.is_empty() {
            return;
        }
        self.flights = flights;
        self.flights_version += 1;
    }

    /// Throws `material` from `from`; it is written to the grid at `to` after `duration` ticks.
    pub fn launch(&mut self, from: IVec3, to: IVec3, material: MaterialId, duration: u16, arc: Vec3) {
        self.flights.push(Flight {
            from,
            to,
            material,
            age: 0,
            duration: duration.max(1),
            arc,
            in_transit: true,
            hides_destination: false,
        });
        self.flights_version += 1;
    }

    /// Draws a voxel flying from `from` to `to` without touching the grid; the caller has already
    /// removed it (for example, vacuumed grains streaming into the nozzle).
    pub fn fly(&mut self, from: IVec3, to: IVec3, material: MaterialId, duration: u16) {
        self.flights.push(Flight {
            from,
            to,
            material,
            age: 0,
            duration: duration.max(1),
            arc: Vec3::ZERO,
            in_transit: false,
            hides_destination: false,
        });
        self.flights_version += 1;
    }

    /// Ages every flight by one tick and lands the ones that arrived. Call once per tick, before
    /// the automaton runs, so landed matter takes part in that tick.
    pub fn advance_flights(&mut self) {
        if self.flights.is_empty() {
            return;
        }
        let flights = std::mem::take(&mut self.flights);
        let mut airborne = Vec::with_capacity(flights.len());
        for mut flight in flights {
            flight.age += 1;
            if flight.age < flight.duration {
                airborne.push(flight);
            } else if flight.in_transit {
                self.land(&flight);
            }
        }
        self.flights = airborne;
        self.flights_version += 1;
    }

    /// Records this tick's voxel moves as one-tick flights.
    pub fn record_moves(&mut self, moves: impl Iterator<Item = (IVec3, IVec3, MaterialId)>) {
        let before = self.flights.len();
        for (from, to, material) in moves.take(MAX_MOVE_FLIGHTS) {
            self.flights.push(Flight {
                from,
                to,
                material,
                age: 0,
                duration: 1,
                arc: Vec3::ZERO,
                in_transit: false,
                hides_destination: true,
            });
        }
        if self.flights.len() != before {
            self.flights_version += 1;
        }
    }

    fn land(&mut self, flight: &Flight) {
        let up = self.up_at(flight.to.as_vec3() + Vec3::splat(0.5));
        let a = up.abs();
        let axis = if a.x >= a.y && a.x >= a.z { Vec3::X } else if a.y >= a.z { Vec3::Y } else { Vec3::Z };
        let step = (axis * up.dot(axis).signum()).as_ivec3();
        let mut p = flight.to;
        for _ in 0..LANDING_SEARCH {
            if !self.in_bounds(p) {
                return;
            }
            if self.get(p) == AIR {
                self.set(p, flight.material);
                return;
            }
            p += step;
        }
    }
}
