//! Buried ice basins ("frozen oceans").
//!
//! A basin is a wide, shallow lens of solid ice below the regolith. Its horizontal footprint,
//! thickness and roof gap are smooth functions of direction on the sphere, built once into
//! cube maps; a voxel only needs two map lookups and its depth below the real surface. Nothing
//! is stored per voxel, so evicted and regenerated chunks always agree.

use glam::Vec3;
use vi_core::config::{IceOceanConfig, WorldConfig};
use vi_core::noise::{fbm, hash3, rand3, smoothstep, unit_f32};

use crate::cubemap::CubeMap;

/// Angular padding added around a basin by the conservative lookup map, radians. Larger than the
/// direction span between two samples of a chunk-sized box in the ice depth band.
const REACH_PAD: f32 = 0.06;
/// Basin silhouette: strength of the lobes and of the high-frequency shore crinkle.
const LOBE_2: f32 = 0.30;
const LOBE_3: f32 = 0.18;
const CRINKLE: f32 = 0.22;
/// Rock islands: noise above this level removes ice.
const ISLAND_FROM: f32 = 0.58;
const ISLAND_TO: f32 = 0.74;

struct Basin {
    dir: Vec3,
    u: Vec3,
    v: Vec3,
    radius: f32,
    phase_a: f32,
    phase_b: f32,
}

/// Deterministic ice basin field for one world.
pub struct IceOceanGenerator {
    /// Ice thickness, voxels; 0 outside basins.
    thickness: CubeMap,
    /// Rock roof between the cover and the ice, voxels.
    gap: CubeMap,
    /// 1 near any basin (padded), 0 elsewhere: conservative gate for box tests.
    reach: CubeMap,
    max_thickness: f32,
    max_gap: f32,
}

impl IceOceanGenerator {
    /// Builds the basin maps. `None` when ice is disabled or no basin fits.
    pub fn new(cfg: &WorldConfig, spawn: Vec3, res: u32) -> Option<Self> {
        let ice = &cfg.ice;
        if !ice.enabled || ice.basin_count == 0 || ice.thickness_max_m <= 0.0 {
            return None;
        }
        let basins = place_basins(ice, cfg.seed, spawn);
        if basins.is_empty() {
            return None;
        }
        let res = res.clamp(96, 512);
        let seed = cfg.seed;
        let thick_min = cfg.voxels(ice.thickness_min_m.max(0.0));
        let thick_max = cfg.voxels(ice.thickness_max_m).max(thick_min);
        let gap_max = cfg.voxels(ice.roof_gap_max_m.max(0.0));
        let shore = ice.shore_taper.clamp(0.05, 1.0);

        let footprint = |dir: Vec3| -> f32 {
            let mut best = -1.0f32;
            for b in &basins {
                let cos = dir.dot(b.dir).clamp(-1.0, 1.0);
                let ang = cos.acos();
                if ang > b.radius * 2.2 {
                    continue;
                }
                let x = dir - b.dir * cos;
                let phi = x.dot(b.v).atan2(x.dot(b.u));
                let lobe = 1.0 + LOBE_2 * (2.0 * phi + b.phase_a).sin() + LOBE_3 * (3.0 * phi + b.phase_b).sin();
                let crinkle = CRINKLE * fbm(dir * 9.0, 3, seed ^ 0x1ce0_0001);
                best = best.max(1.0 - (ang / (b.radius * lobe.max(0.4)) + crinkle));
            }
            let island = smoothstep(ISLAND_FROM, ISLAND_TO, fbm(dir * 13.0, 3, seed ^ 0x1ce0_0002) * 0.5 + 0.5);
            best - island * 0.55
        };
        let thickness = CubeMap::build(res, |dir| {
            let taper = smoothstep(0.0, shore, footprint(dir));
            if taper <= 0.0 {
                return 0.0;
            }
            let swell = fbm(dir * 2.5, 3, seed ^ 0x1ce0_0003) * 0.5 + 0.5;
            taper * (thick_min + (thick_max - thick_min) * swell.clamp(0.0, 1.0))
        });
        let gap = CubeMap::build(res, |dir| {
            let n = fbm(dir * 4.0, 3, seed ^ 0x1ce0_0004) * 0.5 + 0.5;
            gap_max * smoothstep(0.45, 0.8, n)
        });
        let reach = CubeMap::build((res / 2).max(48), |dir| {
            let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let u = dir.cross(axis).normalize();
            let v = dir.cross(u);
            let near = |d: Vec3| thickness.sample(d.normalize()) > 0.0;
            let ring = [u, -u, v, -v, (u + v).normalize(), (u - v).normalize(), (-u + v).normalize(), (-u - v).normalize()];
            let hit = near(dir) || ring.iter().any(|t| near(dir + *t * REACH_PAD) || near(dir + *t * REACH_PAD * 0.5));
            if hit { 1.0 } else { 0.0 }
        });
        Some(Self { max_thickness: thickness.min_max().1, max_gap: gap.min_max().1, thickness, gap, reach })
    }

    /// Ice thickness under `dir`, voxels.
    #[inline]
    pub fn thickness_at(&self, dir: Vec3) -> f32 {
        self.thickness.sample(dir)
    }

    /// Whether the voxel at `depth` below the surface, along `dir`, is ice. `cover` is the
    /// regolith blanket depth that the roof gap is measured from, voxels.
    #[inline]
    pub fn contains(&self, dir: Vec3, depth: f32, cover: f32) -> bool {
        if depth < cover {
            return false;
        }
        let thickness = self.thickness.sample(dir);
        if thickness < 0.5 {
            return false;
        }
        let top = cover + self.gap.sample(dir);
        depth >= top && depth <= top + thickness
    }

    /// Depth range `(top, bottom)` of the ice below the surface along `dir`, voxels; `None`
    /// where there is no ice. For cross-section drawings.
    pub fn span_at(&self, dir: Vec3, cover: f32) -> Option<(f32, f32)> {
        let thickness = self.thickness.sample(dir);
        if thickness < 0.5 {
            return None;
        }
        let top = cover + self.gap.sample(dir);
        Some((top, top + thickness))
    }

    /// Deepest possible ice below the surface for a cover no deeper than `cover_max`, voxels.
    pub fn max_depth(&self, cover_max: f32) -> f32 {
        cover_max + self.max_gap + self.max_thickness + 1.0
    }

    /// Conservative: `false` only when no ice can lie inside the box. `dirs` are directions from
    /// the moon centre to sample points of the box; `depth_min` is the box's smallest depth
    /// below the local surface and `cover_max` the deepest regolith/consolidated cover.
    pub fn intersects(&self, dirs: impl IntoIterator<Item = Vec3>, depth_min: f32, cover_max: f32) -> bool {
        if depth_min > self.max_depth(cover_max) {
            return false;
        }
        dirs.into_iter().any(|d| self.reach.sample(d) > 0.0)
    }
}

/// Basin centres: latitude biased towards the poles, kept clear of the spawn point.
fn place_basins(cfg: &IceOceanConfig, seed: u32, spawn: Vec3) -> Vec<Basin> {
    let spawn = spawn.try_normalize();
    let mut basins = Vec::new();
    let bias = cfg.polar_bias.clamp(0.0, 1.0);
    let (rmin, rmax) = (cfg.radius_min.max(0.02), cfg.radius_max.max(cfg.radius_min.max(0.02)));
    for i in 0..cfg.basin_count.min(64) {
        for attempt in 0..24u32 {
            let cell = glam::IVec3::new(i as i32, attempt as i32, 0x1ce);
            let r = rand3(cell, seed ^ 0x1ce0_1001);
            let signed = r.x * 2.0 - 1.0;
            let y = signed.signum() * signed.abs().powf(1.0 / (1.0 + 2.0 * bias));
            let ring = (1.0 - y * y).max(0.0).sqrt();
            let phi = r.y * std::f32::consts::TAU;
            let dir = Vec3::new(ring * phi.cos(), y, ring * phi.sin());
            let radius = rmin + (rmax - rmin) * unit_f32(hash3(cell, seed ^ 0x1ce0_1002));
            if spawn.is_some_and(|s| s.dot(dir).clamp(-1.0, 1.0).acos() < cfg.spawn_clearance + radius) {
                continue;
            }
            let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
            let u = dir.cross(axis).normalize();
            let v = dir.cross(u);
            let tau = std::f32::consts::TAU;
            basins.push(Basin {
                dir,
                u,
                v,
                radius,
                phase_a: unit_f32(hash3(cell, seed ^ 0x1ce0_1003)) * tau,
                phase_b: unit_f32(hash3(cell, seed ^ 0x1ce0_1004)) * tau,
            });
            break;
        }
    }
    basins
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::load_config;

    fn config() -> WorldConfig {
        let mut cfg = load_config(1024);
        cfg.ice.enabled = true;
        cfg
    }

    #[test]
    fn disabled_or_empty_config_makes_no_ice() {
        let mut cfg = config();
        cfg.ice.enabled = false;
        assert!(IceOceanGenerator::new(&cfg, Vec3::Y, 128).is_none());
        cfg.ice.enabled = true;
        cfg.ice.basin_count = 0;
        assert!(IceOceanGenerator::new(&cfg, Vec3::Y, 128).is_none());
    }

    #[test]
    fn basins_are_wide_deterministic_and_clear_of_spawn() {
        let cfg = config();
        let a = IceOceanGenerator::new(&cfg, Vec3::Y, 160).unwrap();
        let b = IceOceanGenerator::new(&cfg, Vec3::Y, 160).unwrap();
        assert_eq!(a.thickness.data(), b.thickness.data());
        // Area coverage over a fibonacci sphere and the spawn exclusion.
        let n = 20_000;
        let mut covered = 0;
        for i in 0..n {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let ring = (1.0 - y * y).sqrt();
            let phi = i as f32 * 2.399_963;
            let dir = Vec3::new(ring * phi.cos(), y, ring * phi.sin());
            let t = a.thickness_at(dir);
            if t > 0.0 {
                covered += 1;
                assert!(dir.dot(Vec3::Y).acos() > 0.45, "ice near the spawn point");
            }
            assert!(t <= a.max_thickness + 1e-3);
        }
        let share = covered as f32 / n as f32;
        assert!((0.02..0.35).contains(&share), "ice covers {share} of the sphere");
    }

    #[test]
    fn ice_lies_between_roof_and_floor_and_gate_is_conservative() {
        let cfg = config();
        let g = IceOceanGenerator::new(&cfg, Vec3::Y, 160).unwrap();
        let n = 20_000;
        let mut checked = 0;
        for i in 0..n {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let ring = (1.0 - y * y).sqrt();
            let phi = i as f32 * 2.399_963;
            let dir = Vec3::new(ring * phi.cos(), y, ring * phi.sin());
            let t = g.thickness_at(dir);
            if t < 1.0 {
                assert!(!g.contains(dir, 70.0, 55.0));
                continue;
            }
            checked += 1;
            let top = 55.0 + g.gap.sample(dir);
            assert!(!g.contains(dir, top - 1.0, 55.0));
            assert!(g.contains(dir, top + t * 0.5, 55.0));
            assert!(!g.contains(dir, top + t + 1.0, 55.0));
            assert!(g.intersects([dir], top + 1.0, 55.0));
            assert!(!g.intersects([dir], g.max_depth(55.0) + 1.0, 55.0));
        }
        assert!(checked > 100);
    }
}
