//! Soil pressure concentrated by the supplied 16×16 tread drawing.

use std::collections::HashSet;

use glam::Vec3;
use vi_core::units::WORLD_VOXEL_SIZE_M;
use vi_core::{FootPressure, MaterialState, OrientedBox, AIR};
use vi_world::World;

// Extracted without resampling from Sprite-0002.aseprite. '#' removes ground; '.' leaves a ridge.
const TREAD: &str = include_str!("../../../assets/footprint.mask");
const EDGE: usize = 16;

pub(super) fn stamp(world: &mut World, feet: &[OrientedBox; 2], pressure: FootPressure) -> u32 {
    let area = TREAD.bytes().filter(|&p| p == b'#').count() as f32 * WORLD_VOXEL_SIZE_M.powi(2);
    let mut seen = HashSet::new();
    let mut ejecta = Vec::new();
    for (index, foot) in feet.iter().enumerate() {
        if pressure.feet & (1 << index) == 0 {
            continue;
        }
        let up = foot.axes[1];
        let sole = foot.center - up * foot.half.y;
        let Some(response) = pressure.soil_response(world.gravity_at(sole).length(), area, WORLD_VOXEL_SIZE_M) else {
            continue;
        };
        // Contact belongs to the fixed boot, not to a large square floating over nearby ground.
        let touching = (0..=6).any(|i| {
            let cell = (sole + up * (0.5 - i as f32 * 0.5)).floor().as_ivec3();
            world.in_bounds(cell) && world.get(cell) != AIR
        });
        if !touching {
            continue;
        }
        for (z, row) in TREAD.lines().take(EDGE).enumerate() {
            for (x, pixel) in row.bytes().take(EDGE).enumerate() {
                if pixel != b'#' {
                    continue;
                }
                let origin = sole + foot.axes[0] * (x as f32 - 7.5) + foot.axes[2] * (z as f32 - 7.5);
                let surface = (0..=10).find_map(|i| {
                    let cell = (origin + up * (1.5 - i as f32 * 0.5)).floor().as_ivec3();
                    (world.in_bounds(cell) && world.get(cell) != AIR).then_some(cell)
                });
                let Some(surface) = surface else { continue };
                // A machine at the surface shields everything beneath it.
                if world.materials().get(world.get(surface)).state == MaterialState::Machine {
                    continue;
                }
                for layer in 0..response.depth_voxels {
                    let cell = (surface.as_vec3() + Vec3::splat(0.5) - up * layer as f32).floor().as_ivec3();
                    if !world.in_bounds(cell) {
                        continue;
                    }
                    let material = world.materials().get(world.get(cell));
                    let product = material.fracture_product;
                    if material.state != MaterialState::Granular || product == AIR {
                        break;
                    }
                    if seen.insert(cell) {
                        let offset = cell.as_vec3() + Vec3::splat(0.5) - sole;
                        let outward = (offset - up * offset.dot(up)).normalize_or_zero();
                        let velocity = up * response.up_speed + outward * response.outward_speed;
                        ejecta.push((cell, product, velocity));
                    }
                }
            }
        }
    }
    // Gather both soles first so their overlapping squares never excavate the same column twice.
    let mut count = 0;
    for (cell, material, velocity) in ejecta {
        if world.set(cell, AIR) {
            world.launch_grain(cell, material, velocity);
            count += 1;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use glam::{IVec3, Quat};
    use vi_world::test_util::small_world;

    use super::*;

    fn load(load_factor: f32) -> FootPressure {
        FootPressure { mass_kg: 80.0, load_factor, feet: 3 }
    }

    fn pad() -> (World, IVec3, u8, [OrientedBox; 2]) {
        let mut world = small_world(96);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 12.0)).floor().as_ivec3();
        for z in -12..=12 {
            for x in -12..=12 {
                for y in -3..=0 {
                    world.set(base + IVec3::new(x, y, z), sand);
                }
            }
        }
        let foot = OrientedBox {
            center: base.as_vec3() + Vec3::new(0.0, 3.0, 0.0),
            axes: [Vec3::X, Vec3::Y, Vec3::Z],
            half: Vec3::new(3.4, 2.0, 4.6),
        };
        // Coincident contacts also verify that overlap never doubles the excavation depth.
        (world, base, sand, [foot; 2])
    }

    #[test]
    fn tread_matches_the_supplied_16_by_16_stripes_and_preserves_all_material() {
        let (mut world, base, sand, feet) = pad();
        assert_eq!(TREAD.lines().count(), EDGE);
        assert!(TREAD.lines().all(|row| row.len() == EDGE));
        assert_eq!(stamp(&mut world, &feet, load(1.0)), 140);
        assert_eq!(world.grain_count(), 140);
        for z in 0..16 {
            for x in 0..16 {
                let cell = base + IVec3::new(x - 8, 0, z - 8);
                let cut = (1..=14).contains(&x) && z % 3 != 0;
                assert_eq!(world.get(cell), if cut { AIR } else { sand }, "pixel {x}/{z}");
                assert_eq!(world.get(cell - IVec3::Y), sand, "walking only cuts one layer");
            }
        }
        assert_eq!(world.debris_stats().lost, 0);
    }

    #[test]
    fn contact_is_required_and_buildings_are_protected() {
        let (mut world, base, sand, mut feet) = pad();
        for foot in &mut feet {
            foot.center += Vec3::Y * 12.0;
        }
        assert_eq!(stamp(&mut world, &feet, load(50.0)), 0, "airborne boots cannot excavate");
        for foot in &mut feet {
            foot.center -= Vec3::Y * 12.0;
        }
        let machine = world.materials().require("machine_hull").unwrap();
        let protected = base + IVec3::new(-7, 0, -7);
        world.set(protected, machine);
        let moved = stamp(&mut world, &feet, load(12.0));
        assert_eq!(moved, 278);
        assert_eq!(world.grain_count(), moved as usize);
        assert_eq!(world.get(protected), machine);
        assert_eq!(world.get(protected - IVec3::Y), sand);
        assert_eq!(world.get(base + IVec3::new(-6, -1, -7)), AIR, "a hard landing cuts two layers");
        assert_eq!(world.get(base + IVec3::new(-6, -2, -7)), sand);
    }

    #[test]
    fn boot_heading_rotates_the_tread() {
        let (mut world, base, sand, mut feet) = pad();
        let turn = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        for foot in &mut feet {
            foot.axes = foot.axes.map(|axis| turn * axis);
        }
        assert_eq!(stamp(&mut world, &feet, load(1.0)), 140);
        // A 90-degree turn changes horizontal grooves into vertical ones.
        assert_eq!(world.get(base + IVec3::new(-8, 0, -7)), sand);
        assert_eq!(world.get(base + IVec3::new(-7, 0, -7)), AIR);
        assert_eq!(world.get(base + IVec3::new(-5, 0, -7)), sand);
    }

    #[test]
    fn only_the_selected_sole_applies_pressure_and_rock_stays_intact() {
        let (mut world, base, sand, mut feet) = pad();
        feet[1].center += Vec3::X * 4.0;
        let rock = world.materials().require("anorthosite").unwrap();
        let rock_cell = base + IVec3::new(-2, 0, -7);
        world.set(rock_cell, rock);
        let pressure = FootPressure { feet: 2, ..load(1.0) };
        assert!(stamp(&mut world, &feet, pressure) > 0);
        assert_eq!(world.get(base + IVec3::new(-7, 0, -7)), sand, "left sole is unloaded");
        assert_eq!(world.get(base + IVec3::new(10, 0, -7)), AIR, "right sole is loaded");
        assert_eq!(world.get(rock_cell), rock, "body weight cannot fracture rock");
    }

    #[test]
    fn displaced_sand_flies_only_a_few_voxels_and_settles_quickly() {
        let (mut world, base, sand, feet) = pad();
        let before = world.grain_count();
        let moved = stamp(&mut world, &feet, FootPressure { feet: 1, ..load(1.0) });
        assert_eq!(world.grain_count(), before + moved as usize);
        let mut peak_lift = 0.0_f32;
        for _ in 0..60 {
            world.advance_flights();
            world.step_debris(1.0 / 60.0);
            for flight in world.flights() {
                peak_lift = peak_lift.max(flight.to.y - base.y as f32);
                assert!((flight.to.x - base.x as f32).abs() <= 11.0);
                assert!((flight.to.z - base.z as f32).abs() <= 11.0);
            }
        }
        assert!(peak_lift > 0.0 && peak_lift <= 3.1, "soil rose {peak_lift} voxels");
        assert_eq!(world.grain_count(), 0, "contact grains should settle within one second");
        let mut total = 0;
        for z in -18..=18 {
            for x in -18..=18 {
                for y in -5..=8 {
                    total += usize::from(world.get(base + IVec3::new(x, y, z)) == sand);
                }
            }
        }
        assert_eq!(total, 25 * 25 * 4, "all displaced material must return to the grid");
    }
}
