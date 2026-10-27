//! Physics of the moon as a body: how its gravity, spin and sky change while it is taken apart.
//!
//! * [`MassLedger`] books every voxel write as a mass change.
//! * [`MoonBody`] turns the ledger into a gravity field (weaker with less mass, tilted by uneven
//!   mining), a free rotation and the Earth/sun directions that follow from it.
//! * [`GravityGenerator`] is artificial gravity that keeps industry running once the moon's own
//!   pull is gone.
//! * [`Orbit`] classifies flying objects: as mass drops their orbits widen and escape.
//!
//! The crate knows nothing about voxel storage: positions are world voxel coordinates, physics is
//! in SI units.

mod body;
mod field;
mod ledger;
mod orbit;
mod profile;
mod spin;

pub use body::{BodyParams, BodyState, MoonBody};
pub use field::{GravityGenerator, SphereGravity};
pub use ledger::{Cargo, ChangedBlock, LedgerState, MassLedger, Moments};
pub use orbit::{circular_speed, escape_speed, Orbit};
pub use profile::MassProfile;
pub use spin::{Sky, Spin};

#[cfg(test)]
mod tests;
