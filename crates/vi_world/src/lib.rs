//! Voxel storage, moon generation and ray picking.

pub mod chunk;
pub mod dag;
pub mod cubemap;
mod flight;
pub mod debris;
pub mod fracture;
pub mod fragments;
mod sand_ball;
pub mod caves;
pub mod light;
pub mod generator;
pub mod ores;
pub mod spatial;
pub mod ice_oceans;
pub mod raycast;
pub mod stream_order;
pub mod svdag;
pub mod workers;
mod world;
mod archive;

pub use debris::DebrisStats;
pub use fracture::{BondSave, CrackField, FractureLedger, GranularRelease, BOND_AXES};
pub use fragments::{Fragment, FragmentSave, FragmentShape, MAX_FRAGMENT_EXTENT, MAX_FRAGMENT_VOXELS};
pub use chunk::{voxel_index, Brick, Chunk, BRICKS_PER_CHUNK, BRICK_SIZE, BRICK_VOLUME, CHUNK_SIZE};
pub use flight::{Flight, MAX_MOVE_FLIGHTS, FLIGHT_TAG_INTAKE, FLIGHT_TAG_ROCKET};
pub use generator::Generator;
pub use raycast::{raycast, raycast_where, RayHit};
pub use world::{BrickView, DirtyOrigin, GenStats, StreamFrameStats, VoxelWorld, DEFAULT_CACHE_BUDGET_BYTES, FACE_NEIGHBORS};

/// Whether a neighbour step has a face-connected route around solid cells.
/// Granular cells can be traversed geometrically; occupancy of the destination is checked separately.
pub fn clear_diagonal_step(from: glam::IVec3, to: glam::IVec3, mut solid: impl FnMut(glam::IVec3) -> bool) -> bool {
    let delta = to - from;
    let axes = [glam::IVec3::new(delta.x, 0, 0), glam::IVec3::new(0, delta.y, 0), glam::IVec3::new(0, 0, delta.z)];
    let count = axes.iter().filter(|v| **v != glam::IVec3::ZERO).count();
    if count <= 1 { return true; }
    for &first in &axes {
        if first == glam::IVec3::ZERO || solid(from + first) { continue; }
        if count == 2 { return true; }
        for &second in &axes {
            if second != glam::IVec3::ZERO && second != first && !solid(from + first + second) { return true; }
        }
    }
    false
}

#[cfg(test)]
mod diagonal_step_tests {
    use super::clear_diagonal_step;
    use glam::IVec3;

    #[test]
    fn diagonal_corner_blocks_grains_but_a_clear_side_allows_them() {
        let from = IVec3::ZERO;
        let to = IVec3::new(1, -1, 0);
        let solids = [IVec3::X, IVec3::NEG_Y];
        assert!(!clear_diagonal_step(from, to, |cell| solids.contains(&cell)));
        assert!(clear_diagonal_step(from, to, |cell| cell == IVec3::NEG_Y));
        assert!(clear_diagonal_step(from, IVec3::NEG_Y, |_| true));
    }

    #[test]
    fn three_axis_step_requires_a_complete_face_connected_route() {
        let to = IVec3::ONE;
        let solids = [IVec3::X + IVec3::Y, IVec3::Y + IVec3::Z, IVec3::Z + IVec3::X];
        assert!(!clear_diagonal_step(IVec3::ZERO, to, |cell| solids.contains(&cell)));
        assert!(clear_diagonal_step(IVec3::ZERO, to, |cell| cell == solids[0]));
    }
}

/// Helpers for tests in this and downstream crates.
pub mod test_util {
    use std::path::PathBuf;
    use std::sync::Arc;

    use vi_core::config::WorldConfig;
    use vi_core::MaterialRegistry;

    use crate::VoxelWorld;

    pub fn assets_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets")
    }

    pub fn load_materials() -> Arc<MaterialRegistry> {
        Arc::new(MaterialRegistry::load(&assets_dir().join("materials.ron")).expect("materials.ron"))
    }

    /// Stable world fixture with an overridden radius, for fast tests.
    pub fn load_config(radius: u32) -> WorldConfig {
        // Gameplay defaults can change without changing the terrain under machine/physics tests.
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/world.ron");
        let mut cfg: WorldConfig = vi_core::assets::load_ron(&fixture).expect("test world.ron");
        cfg.radius_voxels = radius;
        // Leave room for the full-size launch vehicle and raised factory fixtures.
        cfg.margin_voxels = (24.0 * vi_core::units::VOXELS_PER_METRE) as u32;
        cfg.heightmap_resolution = Some(radius.min(256));
        // Terrain-sensitive fixtures expect the pre-ice crust; ice tests enable it explicitly.
        cfg.ice.enabled = false;
        cfg.caves.enabled = false;
        // Fixtures expect exact, unblocked terrain; chunky tests enable it explicitly.
        cfg.terrain.chunky.enabled = false;
        // Preserve the original small fixtures' layer thickness in voxels. Production worlds
        // retain their metre-based settings; a tiny test moon must still expose every layer.
        let scale = vi_core::units::WORLD_VOXEL_SIZE_M * 6.0;
        cfg.regolith.thickness_m *= scale;
        cfg.regolith.thickness_variation_m *= scale;
        cfg.core.hole_cell_m *= scale;
        cfg
    }

    /// Tiny fixture moon. Its gravity falls off within a few metres of the surface, so loose matter
    /// is set to flow at full speed whatever the altitude; tests of weak gravity use
    /// [`moon_world`].
    pub fn small_world(radius: u32) -> VoxelWorld {
        let mut cfg = load_config(radius);
        cfg.physics.flow_gravity_fraction = 0.0;
        cfg.physics.float_gravity_fraction = 0.0;
        VoxelWorld::generate(&cfg, load_materials()).expect("generate").0
    }

    /// Fixture moon with the project's physics settings, large enough (metres, not decimetres)
    /// for the mass ledger and weak-gravity behaviour to mean something.
    pub fn moon_world(radius: u32) -> VoxelWorld {
        VoxelWorld::generate(&load_config(radius), load_materials()).expect("generate").0
    }
}

#[cfg(test)]
mod tests {
    use glam::{IVec3, Vec3};
    use vi_core::AIR;

    use super::test_util::*;
    use super::*;

    #[test]
    fn startup_is_sparse_and_cold_edits_restore_exactly() {
        let mut world = small_world(96);
        assert_eq!(world.resident_chunks().count(), 0);
        let p = world.center().as_ivec3() + IVec3::Y * 40;
        let i = world.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
        let before = world.get(p);
        assert_ne!(before, AIR);
        world.set(p, AIR);
        world.drain_wake_bricks();
        world.set_idle_eviction(Some(240));
        for _ in 0..241 { world.stream_visible(&[], Vec3::ZERO); }
        assert!(matches!(world.chunk(i), Chunk::Coarse(_)));
        assert_eq!(world.get(p), AIR, "a cold edit must not revert to the generator");
        world.materialize(i);
        assert!(!matches!(world.chunk(i), Chunk::Coarse(_) | Chunk::Procedural));
        assert_eq!(world.get(p), AIR);
        assert_eq!(world.get(p + IVec3::X), world.generator().voxel(p + IVec3::X));
    }

    #[test]
    fn active_simulation_prevents_detail_eviction() {
        let mut world = small_world(96);
        let i = world.chunk_index(VoxelWorld::chunk_of(world.center().as_ivec3())).unwrap();
        world.materialize(i);
        world.protect_simulation(&[i as u32]);
        world.set_idle_eviction(Some(240));
        for _ in 0..250 { world.stream_visible(&[], Vec3::ZERO); }
        assert!(!matches!(world.chunk(i), Chunk::Coarse(_) | Chunk::Procedural));
        world.protect_simulation(&[]);
        world.stream_visible(&[], Vec3::ZERO);
        assert!(matches!(world.chunk(i), Chunk::Procedural));
    }

    #[test]
    fn simulation_update_over_coarse_proxy_uploads_every_chunk() {
        let mut sim = small_world(96);
        let mut view = sim.simulation_snapshot();
        let p = sim.center().as_ivec3() + IVec3::Y * 40;
        let i = sim.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
        sim.materialize(i);
        view.apply_simulation_updates(sim.drain_simulation_updates());
        view.drain_dirty();
        // The render copy archives the cold edit into a coarse proxy.
        view.mark_modified(i);
        view.set_idle_eviction(Some(240));
        for _ in 0..241 { view.stream_visible(&[], Vec3::ZERO); }
        assert!(matches!(view.chunk(i), Chunk::Coarse(_)));
        view.drain_dirty();
        sim.set(p, AIR);
        let updates = sim.drain_simulation_updates();
        assert!(updates.iter().any(|(c, mask, _, _)| *c as usize == i && mask.count_ones() == 1));
        view.apply_simulation_updates(updates);
        let dirty = view.drain_dirty();
        assert_eq!(dirty.iter().find(|(c, _)| *c as usize == i).map(|d| d.1), Some(u64::MAX));
    }

    #[test]
    fn bricked_prediction_snapshot_shares_storage_until_first_write() {
        let mut world = small_world(96);
        let p = world.center().as_ivec3() + IVec3::Y * 40;
        let i = world.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
        world.materialize(i);
        // Ensure a bricked region, even if the generator had uniform storage.
        let original = world.get(p);
        let replacement = if original == AIR { world.materials().require("regolith").unwrap() } else { AIR };
        assert!(world.set(p, replacement));
        let mut fork = world.simulation_snapshot();
        let Chunk::Bricked(a) = world.chunk(i) else { panic!("expected edited region"); };
        let Chunk::Bricked(b) = fork.chunk(i) else { panic!("expected forked region"); };
        assert!(std::sync::Arc::ptr_eq(a, b));
        assert!(fork.set(p, original));
        assert_eq!(world.get(p), replacement);
        assert_eq!(fork.get(p), original);
        let Chunk::Bricked(b) = fork.chunk(i) else { panic!("expected forked region"); };
        assert!(!std::sync::Arc::ptr_eq(a, b));
    }

    #[test]
    fn rollback_restores_pristine_procedural_region_and_clears_edit_flag() {
        let confirmed = small_world(96);
        let mut view = confirmed.simulation_snapshot();
        let p = confirmed.center().as_ivec3() + IVec3::Y * 40;
        let i = confirmed.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
        assert_ne!(confirmed.get(p), AIR);
        assert!(!confirmed.is_modified(i));
        assert!(view.set(p, AIR));
        assert!(view.is_modified(i));
        view.apply_simulation_updates(vec![confirmed.reconciliation_update(i as u32)]);
        assert_eq!(view.get(p), confirmed.get(p));
        assert!(!view.is_modified(i));
        assert_eq!(view.export_edits(), confirmed.export_edits());
        assert_eq!(view.drain_dirty().iter().find(|d| d.0 == i as u32).unwrap().1, u64::MAX);
    }

    #[test]
    fn network_voxel_cache_rehashes_only_changed_regions() {
        let mut world=small_world(96);
        let p=world.center().as_ivec3();
        let q=p+IVec3::X*CHUNK_SIZE;
        let material=world.materials().require("regolith").unwrap();
        for p in [p,q] { world.set(p,if world.get(p)==AIR {material} else {AIR}); }
        let (initial,n)=world.network_voxel_digest();
        assert_eq!(n,2);
        assert_eq!(world.network_voxel_digest(),(initial,0));
        world.set(q,if world.get(q)==AIR {material} else {AIR});
        let (changed,n)=world.network_voxel_digest();
        assert_eq!(n,1); assert_ne!(initial,changed);
        let mut fork=world.simulation_snapshot();
        assert_eq!(fork.network_voxel_digest(),(changed,0));
        fork.import_edits(world.export_edits());
        assert_eq!(fork.network_voxel_digest(),(changed,2));
        for (index,_) in world.export_edits() { fork.materialize(index as usize); }
        assert_eq!(fork.network_voxel_digest(),(changed,0));
    }

    #[test]
    fn network_updates_exclude_pristine_prefetch_but_keep_full_region_edits() {
        let mut world=small_world(96);
        let p=world.center().as_ivec3();
        let index=world.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
        world.materialize(index);
        assert!(world.drain_network_updates().is_empty());
        let replacement=if world.get(p)==AIR {world.materials().require("regolith").unwrap()} else {AIR};
        assert!(world.set(p,replacement));
        world.mark_dirty(index,u64::MAX);
        let updates=world.drain_network_updates();
        assert_eq!(updates.len(),1);
        assert_eq!(updates[0].0,index as u32);
        assert_eq!(updates[0].1,u64::MAX);
        assert!(updates[0].3);
    }

    #[test]
    fn dirty_origin_separates_edits_simulation_and_streaming() {
        let mut sim = small_world(96);
        let mut view = sim.simulation_snapshot();
        let p = sim.center().as_ivec3() + IVec3::Y * 40;
        let i = sim.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
        view.drain_dirty_tagged();
        // A write applied directly to a world is an edit.
        assert!(view.set(p, AIR));
        let tagged = view.drain_dirty_tagged();
        // Materializing a procedural region marks it whole (streaming) before the write marks the brick.
        let (_, _, origin) = *tagged.iter().find(|d| d.0 as usize == i).expect("edit marks the chunk");
        assert!(origin & DirtyOrigin::EDIT != 0 && origin & DirtyOrigin::SIM == 0, "{origin}");
        // A worker result is simulation, whatever the mask.
        sim.materialize(i);
        sim.set(p + IVec3::X, AIR);
        view.apply_simulation_updates(sim.drain_simulation_updates());
        let tagged = view.drain_dirty_tagged();
        assert!(tagged.iter().any(|d| d.0 as usize == i && d.2 == DirtyOrigin::SIM), "{tagged:?}");
        // Origins of one chunk accumulate until drained; the plain drain still works and clears them.
        view.mark_dirty(i, u64::MAX);
        view.mark_dirty_from(i, 1, DirtyOrigin::SIM);
        let tagged = view.drain_dirty_tagged();
        assert_eq!(tagged.iter().find(|d| d.0 as usize == i).map(|d| d.2), Some(DirtyOrigin::STREAM | DirtyOrigin::SIM));
        assert!(view.drain_dirty_tagged().is_empty());
        view.mark_dirty(i, 1);
        assert_eq!(view.drain_dirty().len(), 1);
        assert!(view.drain_dirty_tagged().is_empty());
    }

    #[test]
    fn stream_stats_count_the_last_call_only() {
        let mut world = small_world(96);
        world.stream_visible(&[], Vec3::ZERO);
        let first = world.stream_stats();
        world.stream_visible(&[], Vec3::ZERO);
        let second = world.stream_stats();
        // Counters restart on every call: nothing accumulates between frames.
        assert!(second.started <= first.started.max(32));
        assert_eq!(second.restored, 0);
    }

    #[test]
    fn coarse_proxy_keeps_half_filled_chunks_solid() {
        let mut world = small_world(96);
        let p = world.center().as_ivec3() + IVec3::Y * 40;
        let i = world.chunk_index(VoxelWorld::chunk_of(p)).unwrap();
        world.materialize(i);
        let base = VoxelWorld::chunk_of(p) * 32;
        let stone = world.get(p);
        assert_ne!(stone, AIR);
        // First 8³ chunk: exactly the lower half solid, so its centre voxel (y = 4) is air.
        for z in 0..8 {
            for y in 0..8 {
                for x in 0..8 {
                    world.set(base + IVec3::new(x, y, z), if y < 4 { stone } else { AIR });
                }
            }
        }
        world.drain_wake_bricks();
        world.set_idle_eviction(Some(240));
        for _ in 0..241 { world.stream_visible(&[], Vec3::ZERO); }
        let Chunk::Coarse(coarse) = world.chunk(i) else { panic!("expected a coarse proxy") };
        // The centre sample (y = 4) is air, but half of the chunk is solid.
        assert_eq!(coarse[0], stone);
    }

    #[test]
    fn empty_space_skipping_keeps_remote_buildings_pickable() {
        let mut world = small_world(384);
        let hull = world.materials().require("machine_hull").unwrap();
        let p = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0)).floor().as_ivec3();
        world.set(p, hull);
        let origin = p.as_vec3() + Vec3::splat(0.5) + Vec3::Y * 400.0;
        let hit = raycast(&world, origin, Vec3::NEG_Y, 500.0).expect("remote voxel");
        assert_eq!(hit.cell, p);
        assert_eq!(hit.normal, IVec3::Y);
        assert!((hit.distance - 399.5).abs() < 0.001);
    }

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
        // A 30 m moon, so the 12.8 m ledger blocks resolve a pit in one flank.
        let mut world = moon_world(1200);
        let c = world.center();
        let probe = c + Vec3::Y * world.generator().radius();
        let before = world.gravity_at(probe);

        // Quarry the +X flank. A real pit holds hundreds of millions of voxels; a small ball is
        // carved voxel by voxel to check the booking, the rest of the pit is lumped mass.
        let hole = (c + Vec3::X * 800.0).as_ivec3();
        let mut removed = 0u32;
        for z in -10..=10 {
            for y in -10..=10 {
                for x in -10..=10 {
                    let o = IVec3::new(x, y, z);
                    if o.length_squared() <= 100 && world.get(hole + o) != AIR {
                        world.set(hole + o, AIR);
                        removed += 1;
                    }
                }
            }
        }
        assert!(removed > 1000);
        world.body_mut().tick(0.0);
        let carved = world.body().mass_fraction();
        assert!(carved < 1.0, "voxel removal was not booked");
        let kg = 0.04 * world.body().intact_mass_kg();
        world.body_mut().add_mass(hole.as_vec3(), -kg);
        world.body_mut().tick(0.0);
        let after = world.gravity_at(probe);
        assert!(world.body().mass_fraction() < carved - 0.039, "mass {}", world.body().mass_fraction());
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
