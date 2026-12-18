//! Soil pressure concentrated by the 4×4 tread drawing (0.4 m).

use std::collections::HashSet;

use glam::Vec3;
use vi_core::units::WORLD_VOXEL_SIZE_M;
use vi_core::{FootPressure, MaterialState, OrientedCapsule, AIR};
use vi_world::VoxelWorld;

// Black pixels of the boot tread, one pixel per world voxel; assets/footprint.mask is the source of truth.
// '#' presses the tread into the ground; '.' preserves the white gaps.
const TREAD: &str = include_str!("../../../assets/footprint.mask");
const EDGE: usize = 4;
/// Pixel-centre offset that puts the mask centre under the sole centre.
const CENTER: f32 = (EDGE as f32 - 1.0) * 0.5;

/// Sole samples have no volume or collision behavior: they are purely the tread pattern
/// under the bottom of the one authoritative capsule, aligned to the tangent heading.
#[derive(Clone, Copy)]
struct TreadContact {
    sole: Vec3,
    axes: [Vec3; 3],
}

fn capsule_treads(capsule: OrientedCapsule, look: Vec3) -> [TreadContact; 2] {
    let up = capsule.axis.normalize_or(Vec3::Y);
    let tangent = look - up * look.dot(up);
    let heading = if tangent.length_squared() > 1e-8 { tangent.normalize() } else { up.any_orthonormal_vector() };
    let right = heading.cross(up).normalize_or_zero();
    let axes = [right, up, right.cross(up)];
    let bottom = capsule.center - up * (capsule.radius + capsule.half_segment);
    let lateral = (0.16 / WORLD_VOXEL_SIZE_M).min(capsule.radius * 0.55);
    let forward = (0.05 / WORLD_VOXEL_SIZE_M).min(capsule.radius * 0.2);
    [-1.0, 1.0].map(|side| TreadContact { sole: bottom + right * (side * lateral) + heading * forward, axes })
}

pub(super) fn stamp_capsule(world: &mut VoxelWorld, capsule: OrientedCapsule, look: Vec3, pressure: FootPressure) -> u32 {
    if !capsule.center.is_finite() || !capsule.axis.is_finite() || !capsule.radius.is_finite()
        || !capsule.half_segment.is_finite() || capsule.radius <= 0.0 || capsule.half_segment < 0.0 {
        return 0;
    }
    stamp(world, &capsule_treads(capsule, look), pressure)
}

fn stamp(world: &mut VoxelWorld, feet: &[TreadContact; 2], pressure: FootPressure) -> u32 {
    let area = TREAD.bytes().filter(|&p| p == b'#').count() as f32 * WORLD_VOXEL_SIZE_M.powi(2);
    let mut seen = HashSet::new();
    let mut ejecta = Vec::new();
    let mut energy_j = 0.0;
    let mut impulse_ns = 0.0;
    for (index, foot) in feet.iter().enumerate() {
        if pressure.feet & (1 << index) == 0 {
            continue;
        }
        let up = foot.axes[1];
        let sole = foot.sole;
        let Some(response) = pressure.soil_response(world.gravity_at(sole).length(), area, WORLD_VOXEL_SIZE_M) else {
            continue;
        };
        // A footprint sample must have actual nearby terrain support, not floating tread pixels.
        let touching = (0..=6).any(|i| {
            let cell = (sole + up * (0.5 - i as f32 * 0.5)).floor().as_ivec3();
            world.in_bounds(cell) && world.get(cell) != AIR
        });
        if !touching {
            continue;
        }
        energy_j += response.ejecta_energy_j;
        impulse_ns += response.ejecta_impulse_ns;
        for (z, row) in TREAD.lines().take(EDGE).enumerate() {
            for (x, pixel) in row.bytes().take(EDGE).enumerate() {
                if pixel != b'#' {
                    continue;
                }
                let origin = sole + foot.axes[0] * (x as f32 - CENTER) + foot.axes[2] * (z as f32 - CENTER);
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
                        let velocity = (up + outward * 0.65).normalize();
                        ejecta.push((cell, product, velocity));
                    }
                }
            }
        }
    }
    // Gather both soles first so their overlapping squares never excavate the same column twice.
    let mass_kg: f32 = ejecta.iter().map(|(_, material, _)| {
        world.materials().get(*material).density * 1000.0 * WORLD_VOXEL_SIZE_M.powi(3)
    }).sum();
    if mass_kg <= 0.0 { return 0; }
    let speed = (2.0 * energy_j / mass_kg).sqrt().min(impulse_ns / mass_kg);
    let mut count = 0;
    for (cell, material, velocity) in ejecta {
        if world.set(cell, AIR) {
            world.launch_grain(cell, material, velocity * speed);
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
        FootPressure { mass_kg: 100.0, load_factor: 1.0, impact_speed_m_s: (load_factor - 1.0).max(0.0) * (4.0 / 7.0), feet: 3 }
    }

    fn pad() -> (VoxelWorld, IVec3, u8, [TreadContact; 2]) {
        pad_at_radius(96)
    }

    fn pad_at_radius(radius: u32) -> (VoxelWorld, IVec3, u8, [TreadContact; 2]) {
        let mut world = small_world(radius);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 12.0)).floor().as_ivec3();
        for z in -12..=12 {
            for x in -12..=12 {
                for y in -3..=0 {
                    world.set(base + IVec3::new(x, y, z), sand);
                }
            }
        }
        let foot = TreadContact {
            sole: base.as_vec3() + Vec3::Y,
            axes: [Vec3::X, Vec3::Y, Vec3::Z],
        };
        // Coincident contacts also verify that overlap never doubles the excavation depth.
        (world, base, sand, [foot; 2])
    }

    #[test]
    fn actual_capsule_pressure_is_grounded_and_conserves_material() {
        let (mut world, base, _, _) = pad();
        let capsule = OrientedCapsule { center: base.as_vec3() + Vec3::Y * 9.0, axis: Vec3::Y, radius: 3.0, half_segment: 5.0 };
        let airborne = OrientedCapsule { center: capsule.center + Vec3::Y * 12.0, ..capsule };
        assert_eq!(stamp_capsule(&mut world, airborne, Vec3::NEG_Z, load(4.0)), 0);
        let moved = stamp_capsule(&mut world, capsule, Vec3::NEG_Z, load(4.0));
        assert!(moved > 0);
        assert_eq!(world.grain_count(), moved as usize);
        assert_eq!(world.debris_stats().lost, 0);
    }

    #[test]
    fn tread_matches_the_4_by_4_stripes_and_preserves_all_material() {
        let (mut world, base, sand, feet) = pad();
        assert_eq!(TREAD.lines().count(), EDGE);
        assert!(TREAD.lines().all(|row| row.len() == EDGE));
        assert_eq!(stamp(&mut world, &feet, load(1.0)), 12);
        assert_eq!(world.grain_count(), 12);
        for z in 0..4 {
            for x in 0..4 {
                let cell = base + IVec3::new(x - 2, 0, z - 2);
                let cut = x == 0 || x == 3 || matches!(z, 0 | 3);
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
            foot.sole += Vec3::Y * 12.0;
        }
        assert_eq!(stamp(&mut world, &feet, load(50.0)), 0, "airborne boots cannot excavate");
        for foot in &mut feet {
            foot.sole -= Vec3::Y * 12.0;
        }
        let machine = world.materials().require("machine_hull").unwrap();
        let protected = base + IVec3::new(-2, 0, -2);
        world.set(protected, machine);
        let moved = stamp(&mut world, &feet, load(8.0));
        assert_eq!(moved, 22, "12 tread voxels x 2 layers, minus the shielded column");
        assert_eq!(world.grain_count(), moved as usize);
        assert_eq!(world.get(protected), machine);
        assert_eq!(world.get(protected - IVec3::Y), sand);
        assert_eq!(world.get(base + IVec3::new(-2, -1, -1)), AIR, "a 4 m/s landing cuts two layers");
        assert_eq!(world.get(base + IVec3::new(-2, -2, -1)), sand);
    }

    #[test]
    fn boot_heading_rotates_the_tread() {
        let (mut world, base, sand, mut feet) = pad();
        let turn = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        for foot in &mut feet {
            foot.axes = foot.axes.map(|axis| turn * axis);
        }
        assert_eq!(stamp(&mut world, &feet, load(1.0)), 12);
        // Every black source pixel rotates with the sole, including the outer frame.
        for z in 0..4 {
            for x in 0..4 {
                let cell = base + IVec3::new(z - 2, 0, 1 - x);
                let cut = x == 0 || x == 3 || matches!(z, 0 | 3);
                assert_eq!(world.get(cell), if cut { AIR } else { sand }, "rotated pixel {x}/{z}");
            }
        }
    }

    #[test]
    fn only_the_selected_sole_applies_pressure_and_rock_stays_intact() {
        let (mut world, base, sand, mut feet) = pad();
        feet[1].sole += Vec3::X * 4.0;
        let rock = world.materials().require("anorthosite").unwrap();
        let rock_cell = base + IVec3::new(5, 0, -2);
        world.set(rock_cell, rock);
        let pressure = FootPressure { feet: 2, ..load(1.0) };
        assert!(stamp(&mut world, &feet, pressure) > 0);
        assert_eq!(world.get(base + IVec3::new(-2, 0, -2)), sand, "left sole is unloaded");
        assert_eq!(world.get(base + IVec3::new(5, 0, -1)), AIR, "right sole is loaded");
        assert_eq!(world.get(rock_cell), rock, "body weight cannot fracture rock");
    }

    #[test]
    fn landing_speed_controls_sand_volume_without_creating_energy() {
        let mut previous = 0;
        for speed in [0.0, 4.0, 8.0] {
            let (mut world, _, _, feet) = pad();
            let pressure = FootPressure { mass_kg: 100.0, load_factor: 1.0, impact_speed_m_s: speed, feet: 3 };
            let area = TREAD.bytes().filter(|&p| p == b'#').count() as f32 * WORLD_VOXEL_SIZE_M.powi(2);
            let response = pressure.soil_response(world.gravity_at(feet[0].sole).length(), area, WORLD_VOXEL_SIZE_M).unwrap();
            let count = stamp(&mut world, &feet, pressure);
            let (mass, energy, momentum) = world.debris_kinetics();
            let mean_speed = momentum / mass;
            assert!(count >= previous && mean_speed > 0.0, "speed {speed}: {count} grains at {mean_speed} m/s");
            assert!(energy <= 2.0 * response.ejecta_energy_j as f64 * 1.001);
            assert!(momentum <= 2.0 * response.ejecta_impulse_ns as f64 * 1.001);
            assert_eq!(world.debris_stats().lost, 0);
            previous = count;
        }
    }

    #[test]
    fn displaced_sand_flies_only_a_few_voxels_and_settles_quickly() {
        // Flight duration requires a stable near-surface gravity field; the tiny mask
        // fixture's radius is comparable with the debris field-cache cell size.
        let (mut world, base, sand, feet) = pad_at_radius(640);
        let before = world.grain_count();
        let moved = stamp(&mut world, &feet, FootPressure { feet: 1, ..load(1.0) });
        assert_eq!(world.grain_count(), before + moved as usize);
        let mut peak_lift = 0.0_f32;
        let mut peak_spread = 0.0_f32;
        for _ in 0..60 {
            world.advance_flights();
            world.step_debris(1.0 / 60.0);
            for flight in world.flights() {
                peak_lift = peak_lift.max(flight.to.y - base.y as f32);
                peak_spread = peak_spread.max((flight.to.x - base.x as f32).abs()).max((flight.to.z - base.z as f32).abs());
                assert!((flight.to.x - base.x as f32).abs() <= 11.0);
                assert!((flight.to.z - base.z as f32).abs() <= 11.0);
            }
        }
        assert!(peak_lift > 0.0 && peak_lift <= 3.1, "soil rose {peak_lift} voxels");
        assert!(peak_spread >= 3.5, "soil spread only {peak_spread} voxels from the centre");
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

    /// Repeated hard landings on deep sand: grains must all return and nothing may be lost.
    /// Run: cargo test -p vi_sim --release repeated_landings -- --ignored --nocapture
    #[test]
    #[ignore]
    fn repeated_landings_conserve_sand_under_load() {
        let (mut world, base, _, feet) = pad();
        let count = |world: &VoxelWorld| {
            let mut n = 0;
            for z in -60..=60 { for x in -60..=60 { for y in -80..=40 {
                n += usize::from(world.get(base + IVec3::new(x, y, z)) != AIR);
            } } }
            n
        };
        let before = count(&world);
        let started = std::time::Instant::now();
        let mut stamped = 0;
        for landing in 0..200 {
            let pressure = FootPressure { mass_kg: 100.0, load_factor: 1.0, impact_speed_m_s: 2.0 + (landing % 5) as f32 * 2.0, feet: 3 };
            stamped += stamp(&mut world, &feet, pressure);
            for _ in 0..90 {
                world.advance_flights();
                world.step_debris(1.0 / 60.0);
            }
        }
        let per_stamp_us = started.elapsed().as_micros() / 200;
        println!("landings=200 grains_stamped={stamped} wall_per_landing_incl_settle_us={per_stamp_us} lost={} escaped={}", world.debris_stats().lost, world.debris_stats().escaped);
        assert_eq!(world.grain_count(), 0);
        // The 96-voxel test world has no room for the farthest throws: escaped grains are the only loss.
        assert_eq!(count(&world) + world.debris_stats().escaped as usize, before);
        assert_eq!(world.debris_stats().lost, 0);
    }
}
