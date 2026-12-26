//! Matter in motion between simulation ticks.
//!
//! The grid itself is discrete: a voxel jumps a cell per tick. Flights describe those jumps, the
//! motion of flying debris and grains streaming into the vacuum, so the renderer can draw them as
//! cubes whose position is a function of the tick counter, never of wall-clock time. A flight
//! never changes the grid: it only shows how matter that is already accounted for got there.

use glam::{IVec3, Vec3};
use vi_core::MaterialId;

use crate::VoxelWorld;

/// Most per-tick voxel moves that get animated; the rest just appear at their destination.
pub const MAX_MOVE_FLIGHTS: usize = 65_536;

/// A voxel travelling from `from` to `to` over `duration` simulation ticks.
#[derive(Clone, Copy, Debug)]
pub struct Flight {
    /// Minimum corner of the cube at the start, voxels.
    pub from: Vec3,
    /// Minimum corner of the cube at the end, voxels.
    pub to: Vec3,
    pub material: MaterialId,
    /// Ticks elapsed since launch.
    pub age: u16,
    /// Ticks the flight lasts (at least 1).
    pub duration: u16,
    /// The grid already holds the voxel at `to` (a plain move): that cell is hidden while the
    /// cube is drawn.
    pub hides_destination: bool,
    /// Who drew it: [`FLIGHT_TAG_INTAKE`] marks cubes streaming into a hand tool.
    pub tag: u8,
    /// Zero for a voxel cube; positive radius for a coherent voxel-surfaced sand ball, voxels.
    pub radius: f32,
    /// Outward normal at the grain's source, or zero when it has no source surface.
    pub source_normal: Vec3,
}

/// Cosmetic cubes of matter being pulled into a hand tool.
pub const FLIGHT_TAG_INTAKE: u8 = 1;
/// Cosmetic cargo flight to a specific rocket receiver.
pub const FLIGHT_TAG_ROCKET: u8 = 2;

impl Flight {
    /// The grid cell the cube ends in.
    pub fn destination(&self) -> IVec3 {
        self.to.round().as_ivec3()
    }
}

impl VoxelWorld {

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

    /// Draws a voxel flying from `from` to `to` without touching the grid; the caller has already
    /// moved it (for example, vacuumed grains streaming into the nozzle).
    pub fn fly(&mut self, from: IVec3, to: IVec3, material: MaterialId, duration: u16) {
        self.flights.push(Flight {
            from: from.as_vec3(),
            to: to.as_vec3(),
            material,
            age: 0,
            duration: duration.max(1),
            hides_destination: false,
            tag: 0,
            radius: 0.0,
            source_normal: Vec3::ZERO,
        });
        self.flights_version += 1;
    }

    /// [`Self::fly`] for matter streaming into a hand tool, from a free point to a free point.
    pub fn fly_intake(&mut self, from: Vec3, to: Vec3, material: MaterialId, duration: u16) {
        self.flights.push(Flight {
            from,
            to,
            material,
            age: 0,
            duration: duration.max(1),
            hides_destination: false,
            tag: FLIGHT_TAG_INTAKE,
            radius: 0.0,
            source_normal: Vec3::ZERO,
        });
        self.flights_version += 1;
    }

    /// Like [`Self::fly`], but the grid already holds the voxel at `to`: that cell is hidden
    /// until the cube arrives (machines throwing matter into their output ports).
    pub fn fly_into(&mut self, from: Vec3, to: IVec3, material: MaterialId, duration: u16) {
        self.flights.push(Flight {
            from,
            to: to.as_vec3(),
            material,
            age: 0,
            duration: duration.max(1),
            hides_destination: true,
            tag: 0,
            radius: 0.0,
            source_normal: Vec3::ZERO,
        });
        self.flights_version += 1;
    }

    /// A voxel taken out of the grid at `from` flying to a free point `to` (into a machine).
    pub fn fly_to(&mut self, from: IVec3, to: Vec3, material: MaterialId, duration: u16) {
        self.flights.push(Flight {
            from: from.as_vec3(),
            to,
            material,
            age: 0,
            duration: duration.max(1),
            hides_destination: false,
            tag: 0,
            radius: 0.0,
            source_normal: Vec3::ZERO,
        });
        self.flights_version += 1;
    }

    pub fn fly_rocket_intake(&mut self, from: Vec3, to: Vec3, material: MaterialId, duration: u16) {
        self.fly_intake(from, to, material, duration);
        self.flights.last_mut().unwrap().tag = FLIGHT_TAG_ROCKET;
    }

    /// Ages every flight by one tick and drops the ones that arrived. Call once at the start of
    /// every tick.
    pub fn advance_flights(&mut self) {
        if self.flights.is_empty() {
            return;
        }
        for flight in &mut self.flights {
            flight.age += 1;
        }
        self.flights.retain(|f| f.age < f.duration);
        self.flights_version += 1;
    }

    /// Records this tick's voxel moves as one-tick flights.
    pub fn record_moves(&mut self, moves: impl Iterator<Item = (IVec3, IVec3, MaterialId)>) {
        self.record_moves_over(moves, 1);
    }

    /// Like [`Self::record_moves`], but each cube glides over `duration` ticks: matter that only
    /// steps every few ticks (a slow belt) moves smoothly instead of jumping and resting.
    pub fn record_moves_over(&mut self, moves: impl Iterator<Item = (IVec3, IVec3, MaterialId)>, duration: u16) {
        let before = self.flights.len();
        for (from, to, material) in moves.take(MAX_MOVE_FLIGHTS) {
            self.flights.push(Flight {
                from: from.as_vec3(),
                to: to.as_vec3(),
                material,
                age: 0,
                duration: duration.max(1),
                hides_destination: true,
                tag: 0,
                radius: 0.0,
                source_normal: Vec3::ZERO,
            });
        }
        if self.flights.len() != before {
            self.flights_version += 1;
        }
    }

    /// Records the motion of airborne matter over this tick as one-tick flights.
    #[cfg(test)]
    pub(crate) fn record_flights(&mut self, flights: impl Iterator<Item = (Vec3, Vec3, MaterialId, Vec3)>) {
        let before = self.flights.len();
        for (from, to, material, source_normal) in flights {
            self.flights.push(Flight { from, to, material, age: 0, duration: 1, hides_destination: false, tag: 0, radius: 0.0, source_normal });
        }
        if self.flights.len() != before {
            self.flights_version += 1;
        }
    }
}
