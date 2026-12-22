//! Ground rules for player-built buildings other than foundations: how much of a building may sink
//! into the terrain and how much of its base may hang over air. Autolift solves the same rule, so
//! the height it picks is one the placement check accepts.
//!
//! A building is never rasterised into world voxels. Its footprint is sampled on a coarse grid of
//! columns and one ray per column reads the ground height under it, so the cost depends on the
//! footprint area only, not on the building's volume.

use glam::Vec3;
use vi_core::AIR;
use vi_world::VoxelWorld;

use super::{LineSpec, MachineKind, MachineSystem, PlaceError, Placement, Xform, AUTOLIFT_MARGIN_M};

/// Share of a building's volume that may sit below the terrain surface.
pub const MAX_BURIED_FRACTION: f32 = 0.30;
/// Share of a building's base footprint that may hang over air.
pub const MAX_AIR_FRACTION: f32 = 0.50;
/// A footprint column counts as air when the support under it is this far below the base, metres.
const AIR_GAP_M: f32 = 0.2;
/// Target distance between neighbouring footprint samples, metres, and the most samples per side.
const SAMPLE_SPACING_M: f32 = 0.5;
const MAX_SAMPLES_PER_SIDE: usize = 12;
/// Probe rays start this far above the building's top and read this far below its base, metres.
const PROBE_ABOVE_M: f32 = 4.0;
const PROBE_BELOW_M: f32 = 3.0;
/// Slack for float noise when a fraction is compared with its limit.
const FRACTION_EPS: f32 = 1e-4;
/// Bisection steps of the autolift search.
const LIFT_STEPS: usize = 32;

/// Ground under a building's footprint, one entry per sampled column. Heights are metres along the
/// building's local up from its base; `NEG_INFINITY` when nothing lies within the probe reach.
pub(super) struct GroundProfile {
    height_m: f32,
    /// Top of natural terrain, buildings ignored: decides how deep the building sinks.
    terrain: Vec<f32>,
    /// Top of terrain or of another building: decides whether the base hangs in the air.
    support: Vec<f32>,
}

impl GroundProfile {
    /// Share of the building's volume below the terrain when it is lifted by `lift_m`, 0..1.
    fn buried(&self, lift_m: f32) -> f32 {
        let depth: f32 = self.terrain.iter().map(|&top| ((top - lift_m) / self.height_m).clamp(0.0, 1.0)).sum();
        depth / self.terrain.len() as f32
    }

    /// Share of the base footprint with nothing under it when lifted by `lift_m`, 0..1.
    fn hanging(&self, lift_m: f32) -> f32 {
        let air = self.support.iter().filter(|&&top| top < lift_m - AIR_GAP_M).count();
        air as f32 / self.support.len() as f32
    }

    /// Lowest lift that buries no more than `limit` of the building; zero when it already does not.
    fn lift_to_bury(&self, limit: f32) -> f32 {
        if self.buried(0.0) <= limit {
            return 0.0;
        }
        let (mut low, mut high) = (0.0, self.terrain.iter().copied().fold(0.0, f32::max));
        for _ in 0..LIFT_STEPS {
            let mid = (low + high) * 0.5;
            if self.buried(mid) > limit { low = mid } else { high = mid }
        }
        high
    }
}

fn samples_along(extent_m: f32) -> usize {
    ((extent_m / SAMPLE_SPACING_M).ceil() as usize).clamp(2, MAX_SAMPLES_PER_SIDE)
}

impl MachineSystem {
    /// Samples the ground under `p`'s footprint along its local up.
    pub(super) fn ground_profile(&self, world: &VoxelWorld, p: &Placement) -> GroundProfile {
        let voxel = self.rates.voxel_m;
        let (lo, hi) = Self::column(p);
        let x = Xform::new(p, voxel);
        let down = -(p.rotation * Vec3::Y);
        let start_m = hi.y + PROBE_ABOVE_M;
        let reach = (start_m + PROBE_BELOW_M) / voxel;
        let (nx, nz) = (samples_along(hi.x - lo.x), samples_along(hi.z - lo.z));
        let height_of = |hit: Option<vi_world::RayHit>| hit.map_or(f32::NEG_INFINITY, |hit| start_m - hit.distance * voxel);
        let mut terrain = Vec::with_capacity(nx * nz);
        let mut support = Vec::with_capacity(nx * nz);
        for iz in 0..nz {
            for ix in 0..nx {
                let local = Vec3::new(
                    lo.x + (hi.x - lo.x) * (ix as f32 + 0.5) / nx as f32,
                    start_m,
                    lo.z + (hi.z - lo.z) * (iz as f32 + 0.5) / nz as f32,
                );
                let from = x.to_world(local);
                let top = vi_world::raycast_where(world, from, down, reach, |cell, material| {
                    material != AIR || self.occupied.contains_key(&cell)
                });
                // A building on top hides the terrain below it: look again past the buildings.
                let ground = match top {
                    Some(hit) if self.occupied.contains_key(&hit.cell) => vi_world::raycast_where(world, from, down, reach, |cell, material| {
                        material != AIR && !self.occupied.contains_key(&cell)
                    }),
                    other => other,
                };
                support.push(height_of(top));
                terrain.push(height_of(ground));
            }
        }
        GroundProfile { height_m: (hi.y - lo.y).max(f32::EPSILON), terrain, support }
    }

    /// The ground rules of a single building at its current height. Foundations are exempt: they
    /// exist to level rough ground and stand on legs.
    pub(super) fn check_ground(&self, world: &VoxelWorld, p: &Placement) -> Result<(), PlaceError> {
        if p.kind == MachineKind::Platform {
            return Ok(());
        }
        let profile = self.ground_profile(world, p);
        if profile.buried(0.0) > MAX_BURIED_FRACTION + FRACTION_EPS {
            return Err(PlaceError::TooMuchTerrain);
        }
        if p.kind != MachineKind::TunnelDrill && profile.hanging(0.0) > MAX_AIR_FRACTION + FRACTION_EPS {
            return Err(PlaceError::TooMuchAir);
        }
        Ok(())
    }

    /// Height in metres along the row's local up that buries no building of the row by more than
    /// [`MAX_BURIED_FRACTION`], plus [`AUTOLIFT_MARGIN_M`]. Zero when the row already does, so lifting
    /// twice changes nothing, and for foundations, which are never autolifted. Whether the lifted
    /// row then hangs over too much air is the placement check's call.
    pub fn line_lift_m(&self, world: &VoxelWorld, spec: &LineSpec) -> f32 {
        if matches!(spec.kind, MachineKind::Platform | MachineKind::TunnelDrill) {
            return 0.0;
        }
        let lift = self.line_placements(spec).iter()
            .map(|p| self.ground_profile(world, p).lift_to_bury(MAX_BURIED_FRACTION))
            .fold(0.0f32, f32::max);
        if lift > 0.0 { lift + AUTOLIFT_MARGIN_M } else { 0.0 }
    }

    /// `spec` raised by [`Self::line_lift_m`].
    pub fn line_above_terrain(&self, world: &VoxelWorld, spec: &LineSpec) -> LineSpec {
        let mut adjusted = *spec;
        adjusted.origin += adjusted.rotation * Vec3::Y * (self.line_lift_m(world, spec) / self.rates.voxel_m);
        adjusted
    }
}
