use std::f64::consts::TAU;

use glam::{IVec3, Vec3};
use vi_core::config::PhysicsConfig;

use super::*;

const R: f32 = 100.0;
const CENTER: Vec3 = Vec3::splat(128.0);

/// Uniform 3 g/cm³ moon, 100 voxels of 1 m radius, in a 256-voxel world.
fn moon(config: &PhysicsConfig) -> MoonBody {
    let profile = MassProfile::from_shells(vec![3.0; 100], 1.0, 1.0);
    MoonBody::new(BodyParams {
        profile,
        config,
        center: CENTER,
        voxel_m: 1.0,
        mean_radius: R,
        size_voxels: 256,
        block_shift: 4,
        earth_dir: Vec3::X,
        sun_dir: Vec3::Y,
    })
}

fn fast() -> PhysicsConfig {
    PhysicsConfig { orbit_period_s: 1000.0, ..Default::default() }
}

fn omega(body: &MoonBody) -> f64 {
    body.spin().omega().length()
}

#[test]
fn intact_moon_pulls_radially_with_the_configured_surface_gravity() {
    let mut body = moon(&PhysicsConfig::default());
    body.tick(0.0);
    for dir in [Vec3::X, Vec3::new(1.0, 2.0, -0.5).normalize(), Vec3::NEG_Y] {
        let g = body.gravity_at(CENTER + dir * R);
        assert!((g.length() - 1.62).abs() < 1e-3, "|g| = {}", g.length());
        assert!(g.normalize().dot(-dir) > 0.9999, "not radial");
        assert!(body.up_at(CENTER + dir * R).dot(dir) > 0.9999);
    }
    // Uniform interior: pull grows linearly from the centre.
    let half = body.gravity_at(CENTER + Vec3::Z * (R * 0.5)).length();
    assert!((half - 0.81).abs() < 1e-2, "half-radius pull {half}");
    assert!((body.mass_fraction() - 1.0).abs() < 1e-12);
}

#[test]
fn gravity_weakens_with_the_mass_that_is_left() {
    let mut body = moon(&PhysicsConfig::default());
    let before = body.gravity_at(CENTER + Vec3::X * 150.0).length();
    // Shipping 30 % of the mass out of the core, as two halves placed symmetrically around the
    // centre so the probe sees a pure monopole change.
    let half = -0.15 * body.intact_mass_kg();
    body.add_mass(Vec3::splat(120.0), half);
    body.add_mass(Vec3::splat(136.0), half);
    body.tick(0.0);
    let after = body.gravity_at(CENTER + Vec3::X * 150.0).length();
    assert!((after / before - 0.7).abs() < 0.03, "ratio {}", after / before);
    assert!((body.mass_fraction() - 0.7).abs() < 1e-9);
    assert!((body.gm() / (body.g_const() * body.intact_mass_kg()) - 0.7).abs() < 1e-9);
}

#[test]
fn movement_boundary_tracks_remaining_mass_including_cargo() {
    let mut body = moon(&PhysicsConfig::default());
    let initial_limit = body.boundary_radius();
    let mass = body.intact_mass_kg();
    body.add_mass(CENTER, -0.75 * mass);
    body.refresh();
    assert!((body.boundary_radius() / initial_limit - 0.5).abs() < 1e-6);

    body.set_cargo(vec![Cargo { position: CENTER, mass_kg: 0.75 * mass }]);
    body.refresh();
    assert!((body.boundary_radius() / initial_limit - 1.0).abs() < 1e-6);
}

#[test]
fn empty_moon_has_finite_state_no_natural_gravity_and_no_confinement() {
    for removed_fraction in [1.0, 1.0 + 1e-12] {
        let mut body = moon(&fast());
        // Off-centre bookkeeping deliberately leaves nonzero first and second moments.
        body.add_mass(CENTER + Vec3::X * 50.0, -body.intact_mass_kg() * removed_fraction);
        for _ in 0..3 {
            body.tick(1.0 / 60.0);
        }
        assert_eq!(body.mass_kg(), 0.0);
        assert_eq!(body.gm(), 0.0);
        assert_eq!(body.center_of_mass_m(), Vec3::ZERO);
        assert_eq!(body.spin_inertia(), 0.0);
        assert!(body.spin().omega().is_finite());
        assert!(body.spin().orientation().is_finite());
        assert_eq!(body.boundary_radius(), f32::INFINITY);
        for p in [CENTER, CENTER + Vec3::Y * R, CENTER + Vec3::X * 1000.0] {
            assert_eq!(body.gravity_at(p), Vec3::ZERO);
            assert!(body.up_at(p).is_finite());
            assert_eq!(body.escape_speed_at(p), 0.0);
            assert_eq!(body.circular_speed_at(p), 0.0);
            assert_eq!(body.orbit_of(p, Vec3::ZERO), Orbit::Escaping);
        }
        body.set_generators(vec![GravityGenerator {
            center: CENTER, down: Vec3::NEG_Y, radius: 40.0, strength: 1.62,
        }]);
        assert!(body.gravity_at(CENTER + Vec3::X).y < -1.0);

        // A later cargo delivery must restore a finite mass and boundary.
        body.set_cargo(vec![Cargo { position: CENTER, mass_kg: body.intact_mass_kg() * 0.25 }]);
        body.refresh();
        assert!(body.mass_kg() > 0.0);
        assert!(body.boundary_radius().is_finite());
        assert!(body.center_of_mass_m().is_finite());
    }
}

#[test]
fn uneven_mining_tilts_gravity_towards_the_heavier_side() {
    let mut body = moon(&PhysicsConfig::default());
    // Hollow out the +X side.
    body.add_mass(CENTER + Vec3::X * 70.0, -0.1 * body.intact_mass_kg());
    body.tick(0.0);
    let probe = CENTER + Vec3::Y * R;
    let g = body.gravity_at(probe);
    assert!(g.x < -0.01, "pull should lean away from the hole, got {g:?}");
    assert!(body.up_at(probe).x > 0.0, "local up should lean towards the hole");
    // Opposite side of the hole: the pull is weaker there too (less mass beneath), but stays
    // pointing at the centre.
    let far = body.gravity_at(CENTER + Vec3::NEG_X * R);
    assert!(far.x > 0.0 && far.length() < 1.62);
}

#[test]
fn artificial_gravity_holds_where_the_moon_no_longer_does() {
    let mut body = moon(&PhysicsConfig::default());
    let spot = CENTER + Vec3::new(0.0, 0.0, 600.0);
    assert!(body.gravity_at(spot).length() < 0.1);
    body.set_generators(vec![GravityGenerator { center: spot, down: Vec3::NEG_Y, radius: 40.0, strength: 1.62 }]);
    let g = body.gravity_at(spot + Vec3::X * 5.0);
    assert!(g.y < -1.0 && g.y.abs() > g.x.abs() * 10.0, "{g:?}");
    assert!(body.up_at(spot + Vec3::X * 5.0).y > 0.9);
    // Fades out of reach.
    assert!(body.gravity_at(spot + Vec3::X * 45.0).y.abs() < 1e-3);
}

#[test]
fn loose_matter_floats_and_ground_machinery_slips_in_weak_gravity() {
    let body = moon(&PhysicsConfig::default());
    assert_eq!(body.flow_factor(1.62), 1.0);
    assert_eq!(body.flow_factor(0.0), 0.0);
    assert!(body.flow_factor(0.3) > 0.3 && body.flow_factor(0.3) < 1.0);
    assert_eq!(body.traction(1.62), 1.0);
    assert!((body.traction(0.81) - 0.5).abs() < 1e-6);
    assert_eq!(body.traction(5.0), 1.0);
}

#[test]
fn tidally_locked_moon_keeps_earth_still_while_the_sun_crosses_the_sky() {
    let mut body = moon(&fast());
    let (earth0, sun0) = body.sky_directions();
    assert!((earth0 - Vec3::X).length() < 1e-6 && (sun0 - Vec3::Y).length() < 1e-6);
    for _ in 0..250 {
        body.tick(1.0 / fast().time_scale);
    }
    let (earth, sun) = body.sky_directions();
    assert!((earth - earth0).length() < 1e-4, "Earth drifted to {earth:?}");
    // A quarter of the orbit: the sun has swung 90° about the spin axis (Z for X × Y).
    assert!(sun.dot(sun0).abs() < 1e-3, "sun at {sun:?}");
    assert!((body.spin().period() - 1000.0).abs() < 1e-6);
}

#[test]
fn mining_alone_leaves_the_spin_rate_alone() {
    let mut body = moon(&fast());
    let w0 = omega(&body);
    // 5 % of the mass leaves from near the equator and rides away with the ground.
    let kg = 0.05 * body.intact_mass_kg();
    let at = CENTER + Vec3::new(60.0, 0.0, 0.0);
    body.add_mass(at, -kg);
    body.ship(Cargo { position: at, mass_kg: kg }, Vec3::ZERO);
    body.tick(1.0);
    assert!((omega(&body) / w0 - 1.0).abs() < 1e-9, "spin changed by {}", omega(&body) / w0);
    assert!((body.mass_fraction() - 0.95).abs() < 1e-9);
}

#[test]
fn lifting_rock_out_of_a_deep_pit_slows_the_moon_down() {
    let mut body = moon(&fast());
    let w0 = omega(&body);
    let kg = 0.05 * body.intact_mass_kg();
    // Mined at depth (near the axis it hardly rotates), shipped from the surface where the
    // ground moves fast: the cargo takes more angular momentum than the moon loses inertia.
    let source = CENTER + Vec3::new(20.0, 0.0, 0.0);
    let launch = CENTER + Vec3::new(R, 0.0, 0.0);
    body.add_mass(source, -kg);
    body.ship(Cargo { position: launch, mass_kg: kg }, Vec3::ZERO);
    body.tick(1.0);
    assert!(omega(&body) < w0 * 0.99, "ω {} vs {}", omega(&body), w0);
}

#[test]
fn rock_flung_against_the_spin_can_speed_the_moon_up() {
    let mut body = moon(&fast());
    let w0 = omega(&body);
    let kg = 0.02 * body.intact_mass_kg();
    let at = CENTER + Vec3::new(R, 0.0, 0.0);
    body.add_mass(at, -kg);
    // Spin axis is Z (X × Y); the ground at +X moves along +Y. Throw the cargo backwards.
    body.ship(Cargo { position: at, mass_kg: kg }, Vec3::new(0.0, -50.0, 0.0));
    body.tick(1.0);
    assert!(omega(&body) > w0 * 1.01, "ω {} vs {}", omega(&body), w0);
}

#[test]
fn mass_falling_towards_the_centre_spins_the_moon_up() {
    let mut body = moon(&fast());
    let w0 = omega(&body);
    let kg = 0.05 * body.intact_mass_kg();
    body.add_mass(CENTER + Vec3::new(90.0, 0.0, 0.0), -kg);
    body.add_mass(CENTER + Vec3::new(5.0, 0.0, 0.0), kg);
    body.tick(1.0);
    assert!(omega(&body) > w0 * 1.02, "ω {} vs {}", omega(&body), w0);
    // Nothing left the moon, so its mass is unchanged.
    assert!((body.mass_fraction() - 1.0).abs() < 1e-9);
}

#[test]
fn off_axis_mass_makes_the_spin_precess_without_changing_its_magnitude_much() {
    let mut body = moon(&fast());
    let kg = 0.05 * body.intact_mass_kg();
    body.add_mass(CENTER + Vec3::new(80.0, 0.0, 60.0), -kg);
    let l0 = body.spin().angular_momentum().length();
    for _ in 0..2000 {
        body.tick(0.5);
    }
    let l1 = body.spin().angular_momentum().length();
    assert!((l1 / l0 - 1.0).abs() < 1e-12, "angular momentum must be conserved");
    assert!(body.spin().time() > 999.0);
}

/// Integrates a test mass with leapfrog in the body's field.
fn orbit_radius(body: &mut MoonBody, pos: &mut Vec3, vel: &mut Vec3, seconds: f32, dt: f32, removal_per_second: f64) {
    let steps = (seconds / dt) as usize;
    for _ in 0..steps {
        if removal_per_second != 0.0 {
            body.add_mass(Vec3::splat(120.0), -removal_per_second * dt as f64);
        }
        body.tick(dt);
        *vel += body.gravity_at(*pos) * (0.5 * dt);
        *pos += *vel * dt;
        *vel += body.gravity_at(*pos) * (0.5 * dt);
    }
}

#[test]
fn orbits_widen_as_the_moon_loses_mass_and_unbind_when_it_loses_it_fast() {
    // Circular orbit at 3 radii (real-time spin: the rotating-frame forces are negligible).
    let mut body = moon(&PhysicsConfig::default());
    body.tick(0.0);
    let r0 = 3.0 * R;
    let mut pos = CENTER + Vec3::X * r0;
    let mut vel = Vec3::Y * body.circular_speed_at(pos);
    assert!(body.orbit_of(pos, vel).is_stable(R as f64));

    // Slow loss of 25 % over ~40 orbits: angular momentum is kept, so the radius grows ∝ 1/M.
    let period = TAU * (r0 as f64).powi(1) / body.circular_speed_at(pos) as f64;
    let seconds = (period * 40.0) as f32;
    let rate = 0.25 * body.intact_mass_kg() / seconds as f64;
    orbit_radius(&mut body, &mut pos, &mut vel, seconds, 0.1, rate);
    let r1 = (pos - CENTER).length();
    let expected = r0 / 0.75;
    assert!((r1 / expected - 1.0).abs() < 0.08, "orbit grew to {r1}, expected ~{expected}");
    assert!(body.orbit_of(pos, vel).is_stable(R as f64), "still bound after slow loss");

    // Losing 60 % at once leaves the same object with more energy than the moon can hold.
    body.add_mass(Vec3::splat(120.0), -0.6 * body.intact_mass_kg());
    body.tick(0.0);
    assert_eq!(body.orbit_of(pos, vel), Orbit::Escaping);
}

#[test]
fn ledger_ignores_writes_that_do_not_change_density() {
    let mut l = MassLedger::new(CENTER, 1.0, 256, 4);
    l.record(IVec3::new(10, 10, 10), 2.0, 2.0);
    assert_eq!(l.revision(), 0);
}

#[test]
fn removed_mass_pulls_from_where_it_really_was_inside_its_block() {
    // The block spans 112..128 on each axis; put the removal in its far corner.
    let at = Vec3::new(113.0, 113.0, 113.0);
    let kg = 0.05 * moon(&PhysicsConfig::default()).intact_mass_kg();
    let probe = CENTER + Vec3::new(260.0, 40.0, -30.0);

    let mut body = moon(&PhysicsConfig::default());
    let intact = body.gravity_at(probe);
    body.add_mass(at, -kg);
    body.tick(0.0);
    let measured = body.gravity_at(probe) - intact;

    // A point mass of the same size at the exact spot (no softening, no block).
    let d = at - probe;
    let exact = d * (-(body.g_const() * kg) as f32 / d.length().powi(3));
    let error = (measured - exact).length() / exact.length();
    assert!(error < 0.03, "field error {error}: {measured:?} vs {exact:?}");
}
