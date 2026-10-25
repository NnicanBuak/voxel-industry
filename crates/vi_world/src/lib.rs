//! Voxel storage, moon generation and ray picking.

pub mod chunk;
pub mod cubemap;
pub mod debris;
pub mod generator;
pub mod raycast;
mod world;

pub use debris::{DebrisCloud, DebrisStats};
pub use chunk::{Brick, Chunk, BRICKS_PER_CHUNK, BRICK_SIZE, BRICK_VOLUME, CHUNK_SIZE};
pub use generator::Generator;
pub use raycast::{raycast, RayHit};
pub use world::{GenStats, World, FACE_NEIGHBORS};

/// Helpers for tests in this and downstream crates.
pub mod test_util {
    use std::path::PathBuf;
    use std::sync::Arc;

    use vi_core::config::WorldConfig;
    use vi_core::MaterialRegistry;

    use crate::World;

    pub fn assets_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets")
    }

    pub fn load_materials() -> Arc<MaterialRegistry> {
        Arc::new(MaterialRegistry::load(&assets_dir().join("materials.ron")).expect("materials.ron"))
    }

    /// Project world config with an overridden radius, for fast tests.
    pub fn load_config(radius: u32) -> WorldConfig {
        let mut cfg: WorldConfig = vi_core::assets::load_ron(&assets_dir().join("world.ron")).expect("world.ron");
        cfg.radius_voxels = radius;
        cfg.margin_voxels = 48;
        cfg
    }

    pub fn small_world(radius: u32) -> World {
        World::generate(&load_config(radius), load_materials()).expect("generate").0
    }
}

#[cfg(test)]
mod tests {
    use glam::{IVec3, Vec3};
    use vi_core::AIR;

    use super::test_util::*;
    use super::*;

    #[test]
    fn layers_get_denser_and_pricier_towards_cheese_core() {
        let world = small_world(160);
        let materials = world.materials().clone();
        let center = world.center();
        let surface = world.generator().surface_radius(Vec3::Y);

        let mut last_density = 0.0;
        let mut last_price = 0.0;
        let mut seen = Vec::new();
        let mut r = surface - 0.5;
        while r > 0.5 {
            let p = (center + Vec3::Y * r).floor().as_ivec3();
            let m = world.get(p);
            if m != AIR && seen.last() != Some(&m) {
                let mat = materials.get(m);
                assert!(mat.density >= last_density, "{} lighter than layer above", mat.name);
                assert!(mat.price >= last_price, "{} cheaper than layer above", mat.name);
                last_density = mat.density;
                last_price = mat.price;
                seen.push(m);
            }
            r -= 1.0;
        }
        let cheese = materials.require("cheese").unwrap();
        assert_eq!(*seen.last().unwrap(), cheese, "centre must be cheese");
        assert!(seen.len() >= 6, "expected most layers on a radial line, got {}", seen.len());
    }

    #[test]
    fn generation_is_deterministic_and_matches_procedural() {
        let a = small_world(96);
        let b = small_world(96);
        let gen = a.generator().clone();
        let size = a.size_voxels();
        for i in 0..20_000 {
            let h = vi_core::noise::hash_u32(i);
            let p = IVec3::new((h % size as u32) as i32, ((h >> 8) % size as u32) as i32, ((h >> 16) % size as u32) as i32);
            assert_eq!(a.get(p), b.get(p));
            assert_eq!(a.get(p), gen.voxel(p), "stored voxel differs from generator at {p}");
        }
    }

    #[test]
    fn set_materializes_and_tracks_changes() {
        let mut world = small_world(96);
        let p = (world.center() + Vec3::new(0.0, 20.0, 0.0)).as_ivec3();
        let before = world.get(p);
        assert_ne!(before, AIR);
        assert!(world.set(p, AIR));
        assert_eq!(world.get(p), AIR);
        assert!(!world.drain_dirty().is_empty());
        assert!(!world.drain_wake().is_empty());
    }

    #[test]
    fn raycast_hits_surface_from_space() {
        let world = small_world(96);
        let origin = world.center() + Vec3::Y * 200.0;
        let hit = raycast(&world, origin, Vec3::NEG_Y, 400.0).expect("hit");
        assert_eq!(hit.normal, IVec3::Y);
        assert_eq!(world.get(hit.cell + hit.normal), AIR);
    }

    #[test]
    fn intact_moon_pulls_radially_with_configured_surface_gravity() {
        let world = small_world(96);
        let surface = world.generator().radius();
        for dir in [Vec3::Y, Vec3::new(1.0, 0.3, -0.7).normalize(), Vec3::NEG_Z] {
            let p = world.center() + dir * surface;
            let g = world.gravity_at(p);
            assert!((g.length() - 1.62).abs() < 0.05, "|g| = {}", g.length());
            assert!(world.up_at(p).dot(dir) > 0.999, "not radial");
        }
        assert!((world.body().mass_fraction() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn carving_one_side_weakens_gravity_and_tilts_it() {
        let mut world = small_world(96);
        let c = world.center();
        let probe = c + Vec3::Y * world.generator().radius();
        let before = world.gravity_at(probe);

        // Scoop a ball out of the +X flank and ship it away.
        let hole = (c + Vec3::X * 45.0).as_ivec3();
        let mut removed = 0u32;
        for z in -20..=20 {
            for y in -20..=20 {
                for x in -20..=20 {
                    let o = IVec3::new(x, y, z);
                    if o.length_squared() <= 400 && world.get(hole + o) != AIR {
                        world.set(hole + o, AIR);
                        removed += 1;
                    }
                }
            }
        }
        assert!(removed > 20_000);
        world.body_mut().tick(0.0);
        let after = world.gravity_at(probe);
        assert!(world.body().mass_fraction() < 0.99, "mass {}", world.body().mass_fraction());
        assert!(after.x < before.x - 0.003, "no lean away from the hole: {before:?} -> {after:?}");
        assert!(after.y.abs() < before.y.abs(), "pull should weaken");
        assert!(world.up_at(probe).x > 0.002);
    }

    #[test]
    fn moving_rubble_around_conserves_mass() {
        let mut world = small_world(96);
        let p = (world.center() + Vec3::new(0.0, 40.0, 0.0)).as_ivec3();
        let m = world.get(p);
        let q = (world.center() + Vec3::new(30.0, 0.0, 0.0)).as_ivec3();
        let there = world.get(q);
        world.set(p, AIR);
        world.set(q, m);
        world.set(q, there);
        world.set(p, m);
        world.body_mut().tick(0.0);
        assert!((world.body().mass_fraction() - 1.0).abs() < 1e-12);
    }
}
