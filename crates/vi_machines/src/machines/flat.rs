//! Placement checks against the averaged ground instead of the voxel grid.
//!
//! The build tool judges its hologram every frame, several times a frame. Rasterising a
//! building into thousands of world voxels for that is far too slow, so while building is on
//! the area around the player is sampled once into a [`BuildSurface`] and every preview check
//! is a handful of box tests. Placing for real still uses the exact voxel checks.

use glam::Vec3;
use vi_core::AIR;
use vi_world::World;

use super::{
    platform_edge_m, platform_leg_offset_m, Clearance, LineSpec, MachineKind, MachineSystem, Obb, PlaceError, Placement,
    Xform, AUTOLIFT_MARGIN_M, PLATFORM_HEIGHT_M, PLATFORM_MAX_LEG_M, SEAM_LAYERS,
};

/// Rays used to average the ground: a centre ray and this many rings of [`SAMPLE_SPOKES`] each.
const SAMPLE_RINGS: usize = 3;
const SAMPLE_SPOKES: usize = 8;

/// Mean ground level around the player: the sphere about the planet's centre through the average
/// radius of the terrain that was sampled. Under one building it is flat to within a few
/// centimetres, but unlike a single plane it also follows the curvature of a small moon, which
/// drops a couple of metres within the build range.
#[derive(Clone, Copy, Debug)]
pub struct BuildSurface {
    centre: Vec3,
    radius: f32,
    planet: Vec3,
    level: f32,
}

impl BuildSurface {
    /// A surface at a chosen level, for tests that need terrain the sampler would not find.
    #[cfg(test)]
    pub(crate) fn at_level(planet: Vec3, centre: Vec3, radius: f32, level: f32) -> Self {
        Self { centre, radius, planet, level }
    }

    /// Whether `point` (world voxels) lies inside the sampled ball.
    pub fn covers(&self, point: Vec3) -> bool {
        point.distance_squared(self.centre) <= self.radius * self.radius
    }

    /// Height of `point` above the averaged ground, voxels; negative below it.
    pub fn height(&self, point: Vec3) -> f32 {
        (point - self.planet).length() - self.level
    }
}

impl MachineSystem {
    /// Averages the ground within `radius` voxels of `centre`. Buildings do not count as ground, so
    /// a foundation under the player does not raise the level. `None` when no ray finds terrain.
    pub fn sample_build_surface(&self, world: &World, centre: Vec3, radius: f32) -> Option<BuildSurface> {
        let planet = world.center();
        let up = (centre - planet).try_normalize()?;
        let side = up.any_orthonormal_vector();
        let forward = up.cross(side);
        let mut offsets = vec![Vec3::ZERO];
        for ring in 1..=SAMPLE_RINGS {
            let r = radius * ring as f32 / SAMPLE_RINGS as f32;
            for spoke in 0..SAMPLE_SPOKES {
                let angle = spoke as f32 / SAMPLE_SPOKES as f32 * std::f32::consts::TAU;
                offsets.push(side * (angle.cos() * r) + forward * (angle.sin() * r));
            }
        }
        let height = (centre - planet).length();
        let (mut sum, mut hits) = (0.0f32, 0u32);
        for offset in offsets {
            let Some(dir) = (centre + offset - planet).try_normalize() else { continue };
            let from = planet + dir * (height + radius);
            let reach = radius * 3.0;
            let hit = vi_world::raycast_where(world, from, -dir, reach, |cell, material| {
                material != AIR && !self.occupied.contains_key(&cell)
            });
            if let Some(hit) = hit {
                sum += (hit.point - planet).length();
                hits += 1;
            }
        }
        (hits > 0).then(|| BuildSurface { centre, radius, planet, level: sum / hits as f32 })
    }

    /// Bottom corners of a placement's box, world voxels.
    fn bottom_corners(&self, p: &Placement) -> [Vec3; 4] {
        let (lo, hi) = Self::column(p);
        let x = Xform::new(p, self.rates.voxel_m);
        [(lo.x, lo.z), (lo.x, hi.z), (hi.x, lo.z), (hi.x, hi.z)].map(|(cx, cz)| x.to_world(Vec3::new(cx, 0.0, cz)))
    }

    /// [`Self::line_lift_m`] against the averaged ground: the height that puts every building's
    /// lowest bottom corner on it, plus [`AUTOLIFT_MARGIN_M`]; zero when the row already clears it.
    pub fn line_lift_flat(&self, surface: &BuildSurface, spec: &LineSpec) -> f32 {
        self.placements_lift_flat(surface, &self.line_placements(spec))
    }

    /// [`Self::line_lift_flat`] for the cells of a belt route.
    pub fn path_lift_flat(&self, surface: &BuildSurface, path: &[Placement]) -> f32 {
        self.placements_lift_flat(surface, path)
    }

    fn placements_lift_flat(&self, surface: &BuildSurface, placements: &[Placement]) -> f32 {
        let lowest = placements.iter()
            .flat_map(|p| self.bottom_corners(p))
            .map(|corner| surface.height(corner))
            .fold(f32::MAX, f32::min);
        if lowest < 0.0 { -lowest * self.rates.voxel_m + AUTOLIFT_MARGIN_M } else { 0.0 }
    }

    /// [`Self::check_line_exact`] without touching a single world voxel: the world limit, the
    /// reach of a foundation's legs, and box tests against the neighbouring buildings. Terrain is
    /// the caller's business ([`Self::line_lift_flat`]).
    pub fn check_line_flat(&self, world: &World, surface: &BuildSurface, spec: &LineSpec) -> Result<(), PlaceError> {
        let placements = self.line_placements(spec);
        for p in &placements {
            if !self.in_world(world, p) {
                return Err(PlaceError::OutOfWorld);
            }
            if p.kind == MachineKind::Platform {
                self.platform_reach_flat(surface, p)?;
            }
            if p.kind.clearance() == Clearance::Hard && self.overlaps_building(p) {
                return Err(PlaceError::Overlap);
            }
        }
        Ok(())
    }

    /// [`Self::line_soft_overlap`] by box tests.
    pub fn line_soft_overlap_flat(&self, spec: &LineSpec) -> bool {
        self.line_placements(spec).iter().any(|p| p.kind.clearance() == Clearance::Soft && self.overlaps_building(p))
    }

    /// Whether the whole box of `p` lies inside the world.
    pub(super) fn in_world(&self, world: &World, p: &Placement) -> bool {
        self.box_corners(&self.bounds(p)).iter().all(|c| world.in_bounds(c.floor().as_ivec3()))
    }

    fn box_corners(&self, bounds: &Obb) -> [Vec3; 8] {
        std::array::from_fn(|i| {
            let sign = Vec3::new(if i & 1 == 0 { -1.0 } else { 1.0 }, if i & 2 == 0 { -1.0 } else { 1.0 }, if i & 4 == 0 { -1.0 } else { 1.0 });
            bounds.center + bounds.rotation * (bounds.half_extents * sign)
        })
    }

    /// Each leg runs from the deck down to the ground, or to the top of a foundation below it.
    /// Fails when one would be longer than the legs can extend.
    fn platform_reach_flat(&self, surface: &BuildSurface, p: &Placement) -> Result<(), PlaceError> {
        let voxel = self.rates.voxel_m;
        let offset = platform_leg_offset_m(platform_edge_m(p.length_m));
        let x = Xform::new(p, voxel);
        for (sx, sz) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            let foot = Vec3::new(sx * offset, 0.0, sz * offset);
            let ground = (surface.height(x.to_world(foot)) * voxel).max(0.0);
            let leg = self.foundation_top_below(p, foot).map_or(ground, |rest| rest.min(ground));
            if leg > PLATFORM_MAX_LEG_M {
                return Err(PlaceError::NoFoundation);
            }
        }
        Ok(())
    }

    /// Distance from the deck's bottom at local `foot` (metres) down to the top of the nearest
    /// other foundation directly beneath it, metres; `None` when nothing stands there.
    fn foundation_top_below(&self, p: &Placement, foot: Vec3) -> Option<f32> {
        let voxel = self.rates.voxel_m;
        let at = Xform::new(p, voxel).to_world(foot);
        let mut best: Option<f32> = None;
        for m in &self.machines {
            let other = &m.placement;
            if other.kind != MachineKind::Platform || (other.origin == p.origin && other.rotation == p.rotation) {
                continue;
            }
            let half = platform_edge_m(other.length_m) * 0.5;
            let near = (half * 1.5 + PLATFORM_MAX_LEG_M) / voxel;
            if other.origin.distance_squared(at) > near * near {
                continue;
            }
            let local = Xform::new(other, voxel).to_local(at);
            if local.x.abs() > half || local.z.abs() > half {
                continue;
            }
            let down = local.y - PLATFORM_HEIGHT_M;
            if down >= -0.05 {
                best = Some(best.map_or(down.max(0.0), |b| b.min(down.max(0.0))));
            }
        }
        best
    }

    /// Whether the box of `p`, pulled in by the seam all buildings may share, meets another
    /// building's box.
    fn overlaps_building(&self, p: &Placement) -> bool {
        let voxel = self.rates.voxel_m;
        let mut mine = self.bounds(p);
        mine.half_extents = (mine.half_extents - Vec3::splat(SEAM_LAYERS)).max(Vec3::splat(0.01));
        let mine_reach = p.kind.size_m(p.length_m).length() / voxel;
        for m in &self.machines {
            let other = &m.placement;
            // Both origins are bottom centres, so the box diagonals bound the distance.
            let near = mine_reach + other.kind.size_m(other.length_m).length() / voxel;
            if other.origin.distance_squared(p.origin) > near * near {
                continue;
            }
            if obbs_intersect(&mine, &self.bounds(other)) {
                return true;
            }
        }
        false
    }
}

/// Separating-axis test of two oriented boxes.
fn obbs_intersect(a: &Obb, b: &Obb) -> bool {
    let axes_a = [a.rotation * Vec3::X, a.rotation * Vec3::Y, a.rotation * Vec3::Z];
    let axes_b = [b.rotation * Vec3::X, b.rotation * Vec3::Y, b.rotation * Vec3::Z];
    let to = b.center - a.center;
    let radius = |axes: &[Vec3; 3], half: Vec3, axis: Vec3| {
        axes[0].dot(axis).abs() * half.x + axes[1].dot(axis).abs() * half.y + axes[2].dot(axis).abs() * half.z
    };
    let separated = |axis: Vec3| {
        let length = axis.length();
        if length < 1e-5 {
            return false;
        }
        let axis = axis / length;
        to.dot(axis).abs() > radius(&axes_a, a.half_extents, axis) + radius(&axes_b, b.half_extents, axis)
    };
    for axis in axes_a.iter().chain(axes_b.iter()) {
        if separated(*axis) {
            return false;
        }
    }
    for u in &axes_a {
        for v in &axes_b {
            if separated(u.cross(*v)) {
                return false;
            }
        }
    }
    true
}
