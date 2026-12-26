use std::sync::Arc;

use glam::{DMat3, DVec3, Vec3};
use serde::{Deserialize, Serialize};
use vi_core::config::PhysicsConfig;

use crate::field::{GravityGenerator, SphereGravity};
use crate::ledger::{Cargo, LedgerState, MassLedger};
use crate::orbit::Orbit;
use crate::profile::MassProfile;
use crate::spin::{Sky, Spin};

/// Shell width of the tabulated radial gravity, voxels.
const SPHERE_STEP: f32 = 0.5;
/// Softening of block sources relative to the block edge; keeps the field finite and smooth
/// inside the block a mass change is recorded in.
const SOFTENING_BLOCKS: f32 = 0.6;
/// Pull at the outer limit of free movement, as a fraction of the intact moon's surface gravity.
pub const BOUNDARY_GRAVITY_FRACTION: f32 = 0.001;

/// Everything needed to create a [`MoonBody`].
pub struct BodyParams<'a> {
    /// Radial mass distribution of the intact moon.
    pub profile: MassProfile,
    pub config: &'a PhysicsConfig,
    /// Moon centre, world voxel coordinates.
    pub center: Vec3,
    pub voxel_m: f32,
    /// Mean surface radius, voxels; the radius where `surface_gravity` applies.
    pub mean_radius: f32,
    /// World edge, voxels.
    pub size_voxels: i32,
    /// Ledger blocks are `1 << block_shift` voxels wide.
    pub block_shift: u32,
    /// Initial directions of Earth and the sun in the body frame.
    pub earth_dir: Vec3,
    pub sun_dir: Vec3,
}

/// The moon as a physical body whose mass is being taken apart: gravity field, rotation and
/// the sky that follows from them.
///
/// * Gravity weakens as mass is shipped off and tilts towards the heavier side when mining is
///   uneven: the intact moon is a symmetric sphere and every recorded change is added as a
///   (negative or positive) point mass.
/// * Rotation is a free rigid body about the moon's centre: angular momentum only leaves with
///   shipped cargo, so the spin speeds up or slows down with the new distribution of mass.
/// * Its orbit around Earth is independent of its mass, so the sky keeps its schedule.
#[derive(Clone)]
pub struct MoonBody {
    voxel_m: f32,
    center: Vec3,
    mean_radius: f32,
    config: PhysicsConfig,
    profile: Arc<MassProfile>,
    g_const: f64,
    sphere: SphereGravity,
    ledger: MassLedger,
    cargo: Vec<Cargo>,
    generators: Vec<GravityGenerator>,
    spin: Spin,
    sky: Sky,
    softening_m: f32,

    // Rebuilt by `tick`.
    /// Sources of the deviation from the intact moon.
    sources: Vec<Source>,
    sources_revision: u64,
    cargo_dirty: bool,
    mass: f64,
    /// Centre of mass relative to the geometric centre, metres.
    com: DVec3,
    inertia: DMat3,
    shipped_kg: f64,
}

/// What a save file keeps of a [`MoonBody`]; everything else is derived from the world config
/// or rebuilt by [`MoonBody::refresh`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BodyState {
    pub ledger: LedgerState,
    pub generators: Vec<GravityGenerator>,
    pub spin: Spin,
    pub sky: Sky,
    pub shipped_kg: f64,
}

/// Mass change of one block with its dipole, premultiplied by G.
#[derive(Clone, Copy, Debug)]
struct Source {
    /// Block centre, voxels.
    center: Vec3,
    /// G·m, m³/s².
    mu: f32,
    /// G·Σ m·(x − centre), m⁴/s²: shifts the pull towards where the change really sits.
    dipole: Vec3,
}

impl MoonBody {
    pub fn new(params: BodyParams) -> Self {
        let BodyParams { profile, config, center, voxel_m, mean_radius, size_voxels, block_shift, earth_dir, sun_dir } = params;
        let mean_m = mean_radius as f64 * voxel_m as f64;
        let g_const = config.surface_gravity as f64 * mean_m * mean_m / profile.enclosed_kg(mean_radius);

        let entries = (size_voxels as f32 / SPHERE_STEP) as usize + 2;
        let table: Vec<f32> = (0..entries)
            .map(|i| {
                let r = i as f32 * SPHERE_STEP;
                let metres = (r * voxel_m) as f64;
                if metres < 1e-6 {
                    0.0
                } else {
                    (g_const * profile.enclosed_kg(r) / (metres * metres)) as f32
                }
            })
            .collect();
        let gm = g_const * profile.total_kg();
        let sphere = SphereGravity::new(table, SPHERE_STEP, voxel_m, gm);

        let ledger = MassLedger::new(center, voxel_m, size_voxels, block_shift);
        let axis = earth_dir.cross(sun_dir);
        let axis = if axis.length_squared() > 1e-6 { axis.normalize() } else { Vec3::Y };
        let period = config.orbit_period_s as f64;
        let spin = Spin::new(axis.as_dvec3(), period, profile.inertia());
        let sky = Sky::new(earth_dir, sun_dir, axis, period);
        let softening_m = SOFTENING_BLOCKS * (1u32 << block_shift) as f32 * voxel_m;
        let mass = profile.total_kg();
        let inertia = DMat3::from_diagonal(DVec3::splat(profile.inertia()));

        Self {
            voxel_m,
            center,
            mean_radius,
            config: config.clone(),
            profile: Arc::new(profile),
            g_const,
            sphere,
            ledger,
            cargo: Vec::new(),
            generators: Vec::new(),
            spin,
            sky,
            softening_m,
            sources: Vec::new(),
            sources_revision: 0,
            cargo_dirty: false,
            mass,
            com: DVec3::ZERO,
            inertia,
            shipped_kg: 0.0,
        }
    }

    /// Sets the directions of Earth and the sun at time zero (body frame) and restarts the
    /// tidally locked spin about their orbit normal. Call once, before the clock runs.
    pub fn set_initial_sky(&mut self, earth_dir: Vec3, sun_dir: Vec3) {
        let axis = earth_dir.cross(sun_dir);
        let axis = if axis.length_squared() > 1e-6 { axis.normalize() } else { Vec3::Y };
        let period = self.config.orbit_period_s as f64;
        self.spin = Spin::new(axis.as_dvec3(), period, self.profile.inertia());
        self.sky = Sky::new(earth_dir, sun_dir, axis, period);
    }

    /// Copy for threads that only query the field (player, HUD, sky): everything except the
    /// per-block ledger, which stays with the world that records the edits. The copy cannot
    /// record voxels or rebuild its sources.
    pub fn query_copy(&self) -> Self {
        Self { ledger: self.ledger.totals_only(), ..self.clone() }
    }

    /// State for a save file. Call on the body that records the edits, not on a
    /// [`Self::query_copy`], whose ledger has no blocks.
    pub fn save_state(&self) -> BodyState {
        BodyState {
            ledger: self.ledger.state(),
            generators: self.generators.clone(),
            spin: self.spin.clone(),
            sky: self.sky,
            shipped_kg: self.shipped_kg,
        }
    }

    /// Restores a saved [`Self::save_state`] and rebuilds mass totals, inertia and sources.
    /// Cargo is not saved: the next simulation tick pushes it again.
    pub fn restore_state(&mut self, state: &BodyState) {
        self.ledger.restore(&state.ledger);
        self.generators = state.generators.clone();
        self.spin = state.spin.clone();
        self.sky = state.sky;
        self.shipped_kg = state.shipped_kg;
        self.cargo.clear();
        self.cargo_dirty = true;
        self.refresh();
    }

    // --- Mass bookkeeping ---------------------------------------------------------------

    /// Records a voxel changing density; called by the world on every write.
    #[inline]
    pub fn record_voxel(&mut self, p: glam::IVec3, old_density: f32, new_density: f32) {
        self.ledger.record(p, old_density, new_density);
    }

    pub fn ledger(&self) -> &MassLedger {
        &self.ledger
    }

    /// Adds (or with a negative value removes) mass at a position in voxels.
    pub fn add_mass(&mut self, position: Vec3, kg: f64) {
        self.ledger.add_mass(position, kg);
    }

    /// Replaces the list of off-grid mass (backpack, hoppers, machine buffers).
    pub fn set_cargo(&mut self, cargo: Vec<Cargo>) {
        self.cargo = cargo;
        self.cargo_dirty = true;
    }

    /// Ships `cargo` off the moon at `velocity` m/s relative to the ground (zero for a plain
    /// lift-off): its mass and the angular momentum it carries are gone for good.
    pub fn ship(&mut self, cargo: Cargo, velocity: Vec3) {
        let r = self.offset_m(cargo.position);
        self.spin.depart(r, cargo.mass_kg, velocity.as_dvec3());
        self.shipped_kg += cargo.mass_kg;
    }

    /// Total mass shipped off the moon so far, kg.
    pub fn shipped_kg(&self) -> f64 {
        self.shipped_kg
    }

    /// Mass of the intact moon, kg.
    pub fn intact_mass_kg(&self) -> f64 {
        self.profile.total_kg()
    }

    /// Current mass of the moon including cargo still on it, kg.
    pub fn mass_kg(&self) -> f64 {
        self.mass
    }

    /// Current mass as a fraction of the intact moon.
    pub fn mass_fraction(&self) -> f64 {
        self.mass / self.profile.total_kg()
    }

    /// Gravitational parameter G·M of the whole moon as it is now, m³/s².
    pub fn gm(&self) -> f64 {
        self.g_const * self.mass
    }

    pub fn g_const(&self) -> f64 {
        self.g_const
    }

    /// Centre of mass relative to the geometric centre, metres.
    pub fn center_of_mass_m(&self) -> Vec3 {
        self.com.as_vec3()
    }

    fn offset_m(&self, p: Vec3) -> DVec3 {
        (p - self.center).as_dvec3() * self.voxel_m as f64
    }

    // --- Gravity ------------------------------------------------------------------------

    /// Surface gravity of the intact moon, m/s²: the reference for "full" gravity.
    pub fn reference_gravity(&self) -> f32 {
        self.config.surface_gravity
    }

    pub fn center(&self) -> Vec3 {
        self.center
    }

    /// Distance from the moon centre, voxels, where the current mass's monopole pull drops to
    /// [`BOUNDARY_GRAVITY_FRACTION`] of the intact surface gravity. Shrinks as mass leaves;
    /// artificial generators do not affect it. No mass means no confinement (infinite radius).
    pub fn boundary_radius(&self) -> f32 {
        if self.mass == 0.0 {
            return f32::INFINITY;
        }
        let g_min = self.config.surface_gravity as f64 * BOUNDARY_GRAVITY_FRACTION as f64;
        ((self.gm() / g_min).sqrt() / self.voxel_m as f64) as f32
    }

    pub fn voxel_m(&self) -> f32 {
        self.voxel_m
    }

    /// Radial table of the intact moon's pull, for per-voxel evaluation in hot loops.
    pub fn sphere_gravity(&self) -> &SphereGravity {
        &self.sphere
    }

    /// Everything beyond the intact moon's radial pull that varies slowly in space: the
    /// effect of mass that was removed or moved, plus the centrifugal push of the spin.
    /// m/s², pointing the way things fall.
    pub fn deviation_at(&self, p: Vec3) -> Vec3 {
        // Cancel the intact radial table used by field consumers, including the simulation.
        // Approximate negative block sources must not leave residual gravity in an empty world.
        if self.mass == 0.0 {
            return -self.sphere.at(self.center, p);
        }
        let eps2 = self.softening_m * self.softening_m;
        let mut a = Vec3::ZERO;
        for s in &self.sources {
            let d = (s.center - p) * self.voxel_m;
            let r2 = d.length_squared() + eps2;
            let inv3 = 1.0 / (r2 * r2.sqrt());
            // Monopole plus the dipole correction, with Plummer softening on both.
            a += d * (s.mu * inv3) + s.dipole * inv3 - d * (3.0 * s.dipole.dot(d) * inv3 / r2);
        }
        a + self.centrifugal_at(p)
    }

    fn centrifugal_at(&self, p: Vec3) -> Vec3 {
        let r = self.offset_m(p).as_vec3();
        let w = self.spin.omega().as_vec3();
        r * w.length_squared() - w * w.dot(r)
    }

    /// Pull of the artificial gravity generators at `p`, m/s².
    pub fn artificial_at(&self, p: Vec3) -> Vec3 {
        self.generators.iter().map(|g| g.accel(p)).sum()
    }

    /// Total gravity at `p`: where and how hard things fall, m/s².
    pub fn gravity_at(&self, p: Vec3) -> Vec3 {
        self.sphere.at(self.center, p) + self.deviation_at(p) + self.artificial_at(p)
    }

    /// Unit vector pointing away from the ground at `p` (against local gravity). Falls back
    /// to the radial direction where gravity vanishes.
    pub fn up_at(&self, p: Vec3) -> Vec3 {
        let g = self.gravity_at(p);
        if g.length_squared() > 1e-10 {
            -g.normalize()
        } else {
            (p - self.center).normalize_or(Vec3::Y)
        }
    }

    pub fn generators(&self) -> &[GravityGenerator] {
        &self.generators
    }

    /// Replaces the artificial gravity sources.
    pub fn set_generators(&mut self, generators: Vec<GravityGenerator>) {
        self.generators = generators;
    }

    /// How freely loose matter flows under gravity `g` (m/s²): 1 at and above
    /// `flow_gravity_fraction` of the original surface gravity, falling linearly to 0 at
    /// `float_gravity_fraction`, where grains simply hang in place.
    pub fn flow_factor(&self, g: f32) -> f32 {
        let f = g / self.config.surface_gravity;
        let (lo, hi) = (self.config.float_gravity_fraction, self.config.flow_gravity_fraction);
        ((f - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0)
    }

    /// Grip of ground machinery under gravity `g` (m/s²): 1 at the original surface gravity,
    /// proportionally less below it.
    pub fn traction(&self, g: f32) -> f32 {
        (g / self.config.surface_gravity).clamp(0.0, 1.0)
    }

    // --- Rotation and sky ---------------------------------------------------------------

    pub fn spin(&self) -> &Spin {
        &self.spin
    }

    pub fn sky(&self) -> &Sky {
        &self.sky
    }

    /// Unit vectors towards Earth and the sun in the body frame.
    pub fn sky_directions(&self) -> (Vec3, Vec3) {
        self.sky.directions(&self.spin)
    }

    /// Moment of inertia about the current spin axis, kg·m².
    pub fn spin_inertia(&self) -> f64 {
        if self.mass == 0.0 {
            return 0.0;
        }
        let w = self.spin.omega();
        if w.length_squared() == 0.0 {
            return self.profile.inertia();
        }
        let axis = w.normalize();
        axis.dot(self.inertia * axis)
    }

    /// Advances the rotation by `dt` real seconds (scaled by `time_scale`) and refreshes the
    /// caches derived from the ledger.
    pub fn tick(&mut self, dt: f32) {
        self.refresh();
        self.spin.step(self.inertia, dt as f64 * self.config.time_scale as f64);
    }

    /// Advance celestial time with an explicit nominal day length without changing the
    /// physical spin angular momentum or the generation configuration.
    pub fn tick_with_day_length(&mut self, dt: f32, seconds: u32) {
        self.refresh();
        let scale = self.config.orbit_period_s as f64 / seconds.max(1) as f64;
        self.spin.step(self.inertia, dt as f64 * scale);
    }

    /// Rebuilds mass totals, centre of mass, inertia and the point sources.
    pub fn refresh(&mut self) {
        let m = self.ledger.moments();
        let (mut mass, mut first, mut second) = (m.mass, m.first, m.second);
        for c in &self.cargo {
            let x = self.offset_m(c.position);
            mass += c.mass_kg;
            first += x * c.mass_kg;
            second += DMat3::from_cols(x * x.x, x * x.y, x * x.z) * c.mass_kg;
        }
        let total = self.profile.total_kg() + mass;
        self.mass = total.max(0.0);
        // An empty body has no centre of mass. Keep the geometric origin as a finite fallback,
        // also handling a slightly negative total after cancellation of the intact mass.
        self.com = if self.mass > 0.0 { first / self.mass } else { DVec3::ZERO };
        let trace = second.x_axis.x + second.y_axis.y + second.z_axis.z;
        let about_center = DMat3::from_diagonal(DVec3::splat(self.profile.inertia() + trace)) - second;
        // NOTE: the moon spins about its geometric centre. The motion of the centre of mass under
        // uneven mining is not simulated (the orbit around Earth is held fixed), which keeps
        // "mass leaves with the rotating ground" an exact no-op for the spin rate.
        self.inertia = if self.mass > 0.0 { about_center } else { DMat3::ZERO };

        if self.ledger.revision() != self.sources_revision || self.cargo_dirty {
            self.sources_revision = self.ledger.revision();
            self.cargo_dirty = false;
            let g = self.g_const;
            self.sources.clear();
            self.sources.extend(self.ledger.changed_blocks().map(|b| Source {
                center: b.center,
                mu: (g * b.mass_kg) as f32,
                dipole: (b.dipole * g).as_vec3(),
            }));
            self.sources.extend(self.cargo.iter().map(|c| Source {
                center: c.position,
                mu: (g * c.mass_kg) as f32,
                dipole: Vec3::ZERO,
            }));
        }
    }

    // --- Orbits -------------------------------------------------------------------------

    /// What an object at `position` (voxels) moving at `velocity` (m/s, relative to the moon
    /// frame) does under the moon's gravity as it is now.
    pub fn orbit_of(&self, position: Vec3, velocity: Vec3) -> Orbit {
        let r = self.offset_m(position) - self.com;
        Orbit::from_state(self.gm(), r, velocity.as_dvec3())
    }

    /// Speed needed to leave the moon from `position`, m/s.
    pub fn escape_speed_at(&self, position: Vec3) -> f32 {
        let r = (self.offset_m(position) - self.com).length();
        crate::orbit::escape_speed(self.gm(), r) as f32
    }

    /// Speed of a circular orbit through `position`, m/s.
    pub fn circular_speed_at(&self, position: Vec3) -> f32 {
        let r = (self.offset_m(position) - self.com).length();
        crate::orbit::circular_speed(self.gm(), r) as f32
    }

    /// Mean surface radius of the intact moon, voxels.
    pub fn mean_radius(&self) -> f32 {
        self.mean_radius
    }
}
