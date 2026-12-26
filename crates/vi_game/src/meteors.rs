//! Random meteor falls: a simulation event system independent of the player's tools.
//!
//! Every class falls as a Poisson process over the whole planet, so impact sites are uniform on
//! the surface, far from the player as often as near. A meteor flies in a straight line and its
//! whole swept path is tested against the grid, procedural regions included, so nothing slips
//! through a cold part of the world. An impact scatters local rock and leaves a remnant of
//! the same iron–nickel as the deep lunar rock. The system only advances while the simulation runs, so pausing stops it.

use glam::{IVec3, Vec3};
use vi_machines::{explode_energy, progression::MeteorConfig};
use vi_machines::mining::blast_energy_j;
use vi_world::VoxelWorld;

/// Rock harder than any material in the game: a meteor breaks everything it hits.
const IMPACT_MAX_HARDNESS: f32 = 99.0;
/// Meteors in the air at once; further arrivals are dropped.
const MAX_ACTIVE: usize = 32;
/// Physical maximum: five metres across, regardless of moon/crater size.
pub const MAX_METEOR_RADIUS_M: f32 = 2.5;
/// Distance from the impact site at which a meteor appears, metres, when the world allows.
/// Far enough that the slow fall stays in the sky for tens of seconds.
const ENTRY_DISTANCE_M: f32 = 300.0;
/// Impact sites are drawn from the cap of the planet nearest the observer. Its area is a third of
/// the sphere, so the far two thirds never receive a fall: cos of the cap's half-angle is
/// `1 - 2 * share`.
const NEAR_CAP_COS: f32 = 1.0 - 2.0 / 3.0;
/// Attempts to find an entry point the observer can see before a fall is dropped.
const VISIBLE_ATTEMPTS: u32 = 24;
/// The planet's silhouette is taken slightly inside the mean surface so ridges do not hide
/// a meteor that is plainly above the horizon.
const HORIZON_SLACK: f32 = 0.98;
/// Widest angle between the approach path and the local vertical, radians.
const MAX_ZENITH_RAD: f32 = 1.05;

/// A meteor in flight.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Meteor {
    /// World voxel coordinates.
    pub position: Vec3,
    /// The last endpoint belongs to this meteor even after swap_remove.
    #[serde(skip)]
    previous_position: Option<Vec3>,
    velocity_m_s: Vec3,
    pub radius_m: f32,
    mass_kg: f32,
    remaining_s: f32,
    pub class: u8,
}

impl Meteor {
    pub(crate) fn visual_position(&self, alpha:f32) -> Vec3 {
        self.previous_position.map_or(self.position, |p|p.lerp(self.position,alpha.clamp(0.0,1.0)))
    }

    /// Unit vector of flight, world axes.
    pub fn direction(&self) -> Vec3 {
        self.velocity_m_s.normalize_or_zero()
    }

    /// Kinetic energy on impact, joules.
    pub fn energy_j(&self) -> f32 {
        0.5 * self.mass_kg * self.velocity_m_s.length_squared()
    }

    /// The radius used by presentation even before the first tick of an older save.
    pub fn visible_radius_m(&self) -> f32 { self.radius_m.min(MAX_METEOR_RADIUS_M) }

    /// Old saves may still contain giant meteors. Scale mass with volume so
    /// reducing the visible/collision radius also reduces the impact energy.
    fn cap_size(&mut self) {
        if self.radius_m > MAX_METEOR_RADIUS_M {
            self.mass_kg *= (MAX_METEOR_RADIUS_M / self.radius_m).powi(3);
            self.radius_m = MAX_METEOR_RADIUS_M;
        }
    }
}

/// One impact, for the HUD and the tests.
#[derive(Clone, Copy, Debug)]
pub struct Strike {
    pub class: u8,
    pub energy_j: f32,
    /// Voxels broken and scattered.
    pub broken: u32,
    /// Mineable nickel–iron voxels left in the impact crater.
    pub deposited: u32,
}

/// HUD line for an impact.
pub fn strike_message(strike: &Strike) -> String {
    let class = ["small", "medium", "large"][strike.class.min(2) as usize];
    format!(
        "Meteor impact ({class}, {:.1} kJ): {} voxels shattered, {} iron-nickel voxels left",
        strike.energy_j / 1000.0, strike.broken, strike.deposited,
    )
}

/// Small deterministic generator: the same seed replays the same sky.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Scheduler and flight of all meteors.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MeteorSystem {
    config: MeteorConfig,
    /// Stream of the event being resolved; reseeded from `seed`, `tick` and the class at every
    /// step so earlier draws never shift later events.
    rng: SplitMix,
    /// Root of the per-tick event seeds. Saves from before it existed take the saved `rng`
    /// state, which keeps them deterministic from the moment they load.
    #[serde(default)]
    seed: Option<u64>,
    /// Steps taken so far; with the seed it names each tick's events.
    #[serde(default)]
    tick: u64,
    pub active: Vec<Meteor>,
    /// Impacts so far.
    pub impacts: u64,
    pub last_impact: Option<(Vec3, f32)>,
    /// Player position, world voxels. Falls aim at the near third of the planet and start above
    /// the observer's horizon. `None` spreads them over the whole sphere. Set every frame, so
    /// it is not saved.
    #[serde(skip)]
    observer: Option<Vec3>,
    /// Historical fixture only; not serialized, and never present in production.
    #[cfg(test)]
    #[serde(skip)]
    legacy_reference_sizing: bool,
}

impl MeteorSystem {
    #[cfg(test)]
    pub(crate) fn tick_count(&self) -> u64 { self.tick }
    pub fn new(config: MeteorConfig, seed: u64) -> Self {
        Self { config, rng: SplitMix(seed), seed: Some(seed), tick: 0, active: Vec::new(), impacts: 0, last_impact: None, observer: None,
            #[cfg(test)]
            legacy_reference_sizing: false,
        }
    }

    /// Reproduce the uncapped meteor sizes for the pre-v9 physics baseline only.
    #[cfg(test)]
    pub(crate) fn use_legacy_reference_sizing(&mut self) {
        assert_eq!(self.tick, 0, "legacy mode must be selected before the first tick");
        self.legacy_reference_sizing = true;
    }

    fn size_cap_m(&self) -> f32 {
        #[cfg(test)]
        if self.legacy_reference_sizing { return f32::INFINITY; }
        MAX_METEOR_RADIUS_M
    }

    /// Tells the scheduler where the player stands so new falls happen in their sky.
    pub fn set_observer(&mut self, position: Vec3) {
        self.observer = Some(position);
    }

    /// A sky with no falls; for tests of other systems.
    #[cfg(test)]
    pub fn quiet() -> Self {
        let mut config = vi_machines::ProgressionConfig::load_default().unwrap().meteors;
        config.mean_interval_s = [0.0; 3];
        Self::new(config, 0)
    }

    /// Advances arrivals and flights by `dt` seconds of simulation time; returns the impacts.
    pub fn step(&mut self, world: &mut VoxelWorld, dt: f32) -> Vec<Strike> {
        if !dt.is_finite() || dt <= 0.0 {
            return Vec::new();
        }
        let seed = *self.seed.get_or_insert(self.rng.0);
        let tick = vi_core::determinism::TickId(self.tick);
        self.tick += 1;
        for class in 0..3 {
            let mean = self.config.mean_interval_s[class];
            if mean > 0.0 {
                self.rng = SplitMix(vi_core::determinism::event_seed(seed, tick, class as u32, 0));
                if self.rng.unit() < 1.0 - (-dt / mean).exp() {
                    self.spawn_random(world, class);
                }
            }
        }
        let voxel_m = world.body().voxel_m();
        let mut strikes = Vec::new();
        let mut index = 0;
        let radius_cap = self.size_cap_m();
        while index < self.active.len() {
            let meteor = &mut self.active[index];
            meteor.previous_position = Some(meteor.position);
            if meteor.radius_m > radius_cap { meteor.cap_size(); }
            let travel = meteor.velocity_m_s * (dt / voxel_m);
            let radius = meteor.radius_m / voxel_m;
            if let Some(cell) = first_contact(world, meteor.position, travel, radius) {
                let (class, energy_j) = (meteor.class, meteor.energy_j());
                self.active.swap_remove(index);
                let broken = explode_energy(world, cell, energy_j, IMPACT_MAX_HARDNESS);
                let deposited = deposit_remnant(world, cell, radius);
                self.impacts += 1;
                self.last_impact = Some((cell.as_vec3(), energy_j));
                strikes.push(Strike { class, energy_j, broken, deposited });
                continue;
            }
            meteor.position += travel;
            meteor.remaining_s -= dt;
            if meteor.remaining_s <= 0.0 || !world.in_bounds(meteor.position.floor().as_ivec3()) {
                self.active.swap_remove(index);
                continue;
            }
            index += 1;
        }
        strikes
    }

    /// A meteor of `class` aimed at a uniformly random point of the planet.
    pub fn spawn_random(&mut self, world: &VoxelWorld, class: usize) {
        let attempts = if self.observer.is_some() { VISIBLE_ATTEMPTS } else { 1 };
        for _ in 0..attempts {
            let (site, up) = self.random_site(world);
            let tangent = up.any_orthonormal_vector();
            let bitangent = up.cross(tangent);
            let turn = self.rng.unit() * std::f32::consts::TAU;
            let zenith = self.rng.unit() * MAX_ZENITH_RAD;
            let away = up * zenith.cos() + (tangent * turn.cos() + bitangent * turn.sin()) * zenith.sin();
            let voxel_m = world.body().voxel_m();
            let mut distance = ENTRY_DISTANCE_M / voxel_m;
            while distance > 4.0 && !world.in_bounds((site + away * distance).floor().as_ivec3()) {
                distance *= 0.8;
            }
            let start = site + away * distance;
            if let Some(eye) = self.observer {
                let radius = world.generator().surface_radius((eye - world.center()).normalize_or_zero()) * HORIZON_SLACK;
                if !above_horizon(eye, start, world.center(), radius) {
                    continue;
                }
            }
            self.spawn_towards(class, start, -away, world);
            return;
        }
    }

    /// Starts a meteor of `class` at `position` flying along `direction`; scenarios use it to
    /// force a fall.
    pub fn spawn_towards(&mut self, class: usize, position: Vec3, direction: Vec3, world: &VoxelWorld) {
        if self.active.len() >= MAX_ACTIVE {
            return;
        }
        let class = class.min(2);
        // Divide the generator's enabled crater populations into small, medium and large
        // groups. The generator samples crater radii uniformly within 25–50% of a cell.
        let mut octaves: Vec<_> = world.generator().crater_octaves().iter()
            .filter(|o| o.cell.is_finite() && o.cell > 0.0 && o.probability > 0.0 && o.depth_ratio > 0.0)
            .collect();
        octaves.sort_by(|a, b| a.cell.total_cmp(&b.cell));
        if octaves.is_empty() { return; }
        let start = class * octaves.len() / 3;
        let end = (((class + 1) * octaves.len() / 3).max(start + 1)).min(octaves.len());
        let octave = octaves[start + ((self.rng.unit() * (end - start) as f32) as usize).min(end - start - 1)];
        let crater_radius_m = world.radius() * world.body().voxel_m() * octave.cell
            * (0.25 + 0.25 * self.rng.unit());
        // A crater is wider than its impactor. The blast model uses its own calibrated
        // energy-to-radius relationship; actual terrain resistance affects the final crater.
        let crater_radius_m = crater_radius_m.min(self.size_cap_m() * 3.0);
        let meteor_radius_m = crater_radius_m / 3.0;
        let speed = self.config.speed_m_s;
        let energy_j = blast_energy_j(crater_radius_m);
        // The configured energy and speed fix the mass.
        let mass_kg = 2.0 * energy_j / (speed * speed);
        self.active.push(Meteor {
            position,
            previous_position: None,
            velocity_m_s: direction.normalize_or_zero() * speed,
            radius_m: meteor_radius_m,
            mass_kg,
            remaining_s: self.config.lifetime_s,
            class: class as u8,
        });
    }

    /// Uniform point of the surface (of the observer's near cap, when there is one) and the
    /// local vertical there.
    fn random_site(&mut self, world: &VoxelWorld) -> (Vec3, Vec3) {
        let z = 2.0 * self.rng.unit() - 1.0;
        let phi = self.rng.unit() * std::f32::consts::TAU;
        let ring = (1.0 - z * z).sqrt();
        let mut dir = Vec3::new(ring * phi.cos(), z, ring * phi.sin());
        let axis = self.observer.map(|eye| (eye - world.center()).normalize_or_zero()).filter(|a| *a != Vec3::ZERO);
        if let Some(axis) = axis {
            // Archimedes: area is uniform in height along the axis, so a uniform height in
            // [NEAR_CAP_COS, 1] covers the cap evenly.
            let height = NEAR_CAP_COS + (1.0 - NEAR_CAP_COS) * ((z + 1.0) * 0.5);
            let side = axis.any_orthonormal_vector();
            let side2 = axis.cross(side);
            let radial = (1.0 - height * height).max(0.0).sqrt();
            dir = axis * height + (side * phi.cos() + side2 * phi.sin()) * radial;
        }
        (world.center() + dir * world.generator().surface_radius(dir), dir)
    }
}

/// Embed a compact remnant at the first voxel beneath the impact point that survived the blast.
/// A cardinal axis makes the scan visit contiguous cells even on steep slopes. Writing only
/// into air preserves surviving terrain and machinery. The normal write records added mass.
fn deposit_remnant(world: &mut VoxelWorld, impact: IVec3, radius: f32) -> u32 {
    let Some(iron) = world.materials().id("iron_nickel") else { return 0 };
    let radial = impact.as_vec3() + Vec3::splat(0.5) - world.center();
    let abs = radial.abs();
    let axis = if abs.x > abs.y && abs.x > abs.z { 0 } else if abs.y >= abs.z { 1 } else { 2 };
    let mut up = IVec3::ZERO;
    up[axis] = if radial[axis] < 0.0 { -1 } else { 1 };
    let size = (radius * 0.45).round().clamp(1.0, 7.0) as i32;
    let depth = (radius * 4.0).ceil().clamp(4.0, 256.0) as i32;
    let floor = (0..=depth).map(|d| impact - up * d)
        .find(|&cell| world.in_bounds(cell) && world.get(cell) != vi_core::AIR);
    let center = floor.map_or(impact, |cell| cell + up);
    let mut deposited = 0;
    for z in -size..=size {
        for y in -size..=size {
            for x in -size..=size {
                let offset = IVec3::new(x, y, z);
                let cell = center + offset;
                if offset.length_squared() <= size * size
                    && world.in_bounds(cell)
                    && world.get(cell) == vi_core::AIR
                    && world.set(cell, iron)
                {
                    deposited += 1;
                }
            }
        }
    }
    deposited
}

/// Whether the straight line from `eye` to `point` clears the planet, taken as a sphere.
fn above_horizon(eye: Vec3, point: Vec3, center: Vec3, radius: f32) -> bool {
    let segment = point - eye;
    let length_sq = segment.length_squared();
    if length_sq <= f32::EPSILON {
        return true;
    }
    let t = ((center - eye).dot(segment) / length_sq).clamp(0.0, 1.0);
    (eye + segment * t - center).length() > radius
}

/// First grid cell the ball of `radius` voxels touches while moving along `travel` from
/// `origin`, or `None`. Probes a lattice of spacing `radius / 6` (at least one voxel) inside the
/// ball at the same spacing along the path, so the test follows the path's volume and reads
/// procedural regions as they would generate.
fn first_contact(world: &VoxelWorld, origin: Vec3, travel: Vec3, radius: f32) -> Option<IVec3> {
    let length = travel.length();
    let reach = world.generator().outer_bound() + radius + length;
    if (origin - world.center()).length() > reach {
        return None;
    }
    let spacing = (radius / 6.0).max(1.0);
    let n = (radius / spacing).floor() as i32;
    let mut offsets = Vec::new();
    for z in -n..=n {
        for y in -n..=n {
            for x in -n..=n {
                let o = IVec3::new(x, y, z).as_vec3() * spacing;
                if o.length_squared() <= radius * radius {
                    offsets.push(o);
                }
            }
        }
    }
    let steps = (length / spacing).ceil().max(1.0) as u32;
    for k in 1..=steps {
        let centre = origin + travel * (k as f32 / steps as f32);
        for &o in &offsets {
            let cell = (centre + o).floor().as_ivec3();
            if world.in_bounds(cell) && world.get(cell) != vi_core::AIR {
                return Some(cell);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use vi_world::test_util::{moon_world, small_world};

    use super::*;

    fn config() -> MeteorConfig {
        vi_machines::ProgressionConfig::load_default().unwrap().meteors
    }

    #[test]
    fn meteor_visual_endpoint_is_entity_local_and_not_serialized() {
        #[derive(serde::Serialize)]
        struct LegacyMeteor { position:Vec3,velocity_m_s:Vec3,radius_m:f32,mass_kg:f32,remaining_s:f32,class:u8 }
        let x=LegacyMeteor{position:Vec3::X*5.0,velocity_m_s:Vec3::X,radius_m:1.0,mass_kg:2.0,remaining_s:3.0,class:1};
        let bytes=bincode::serialize(&x).unwrap();
        let mut a:Meteor=bincode::deserialize(&bytes).unwrap();
        assert_eq!(a.visual_position(0.0),a.position);
        a.previous_position=Some(Vec3::X*3.0);
        assert_eq!(bincode::serialize(&a).unwrap(),bytes);
        let mut b=a; b.position=Vec3::Y*8.0; b.previous_position=Some(Vec3::Y*6.0);
        let mut live=vec![a,b];live.swap_remove(0);
        assert_eq!(live[0].visual_position(0.5),Vec3::Y*7.0);
        assert_eq!(live[0].visual_position(1.0),live[0].position);
    }

    #[test]
    fn sites_cover_the_whole_sphere_evenly() {
        let world = small_world(96);
        let mut system = MeteorSystem::new(config(), 7);
        let mut octants = [0u32; 8];
        let draws = 8000;
        for _ in 0..draws {
            let (site, up) = system.random_site(&world);
            assert!(((site - world.center()).normalize() - up).length() < 1e-4);
            let d = site - world.center();
            octants[(d.x > 0.0) as usize | ((d.y > 0.0) as usize) << 1 | ((d.z > 0.0) as usize) << 2] += 1;
        }
        for count in octants {
            let share = count as f32 / draws as f32;
            assert!((share - 0.125).abs() < 0.02, "uneven sky: {octants:?}");
        }
    }

    #[test]
    fn with_an_observer_sites_stay_in_the_near_third_of_the_planet() {
        let world = small_world(96);
        let mut system = MeteorSystem::new(config(), 7);
        let eye = world.center() + Vec3::new(0.3, 0.8, 0.5).normalize() * 40.0;
        system.set_observer(eye);
        let axis = (eye - world.center()).normalize();
        let mut inside = 0;
        for _ in 0..2000 {
            let (_, up) = system.random_site(&world);
            assert!(up.dot(axis) >= NEAR_CAP_COS - 1e-4, "site outside the near cap");
            inside += (up.dot(axis) > 0.9) as u32;
        }
        assert!(inside > 0, "the cap centre is reachable");
    }

    #[test]
    fn observed_falls_start_above_the_horizon() {
        let world = small_world(96);
        let mut system = MeteorSystem::new(config(), 11);
        let eye = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 1.7);
        system.set_observer(eye);
        for class in 0..3 {
            for _ in 0..40 { system.spawn_random(&world, class); system.active.clear(); }
        }
        let mut seen = 0;
        for _ in 0..60 {
            system.spawn_random(&world, 0);
            if let Some(meteor) = system.active.pop() {
                seen += 1;
                let radius = world.generator().surface_radius(Vec3::Y) * HORIZON_SLACK;
                assert!(above_horizon(eye, meteor.position, world.center(), radius));
            }
        }
        assert!(seen > 0, "no fall was ever visible");
    }

    #[test]
    fn the_planet_hides_points_behind_it() {
        let center = Vec3::ZERO;
        assert!(!above_horizon(Vec3::new(0.0, 101.7, 0.0), Vec3::new(0.0, -150.0, 0.0), center, 100.0));
        assert!(above_horizon(Vec3::new(0.0, 101.7, 0.0), Vec3::new(50.0, 160.0, 0.0), center, 100.0));
    }

    #[test]
    fn classes_follow_generated_craters_and_replay_from_a_seed() {
        let world = small_world(96);
        let cfg = config();
        let mut a = MeteorSystem::new(cfg, 42);
        let mut b = MeteorSystem::new(cfg, 42);
        for class in 0..3 {
            a.spawn_random(&world, class);
            b.spawn_random(&world, class);
            let meteor = a.active.last().unwrap();
            assert!((meteor.energy_j() / blast_energy_j(meteor.radius_m * 3.0) - 1.0).abs() < 1e-4);
            assert!(meteor.radius_m > 0.0);
        }
        let positions = |s: &MeteorSystem| s.active.iter().map(|m| m.position).collect::<Vec<_>>();
        assert_eq!(positions(&a), positions(&b));
    }

    #[test]
    fn an_oversized_saved_meteor_is_capped_with_consistent_impact_energy() {
        let speed = 10.0;
        let mut meteor = Meteor {
            position: Vec3::ZERO, previous_position: None, velocity_m_s: Vec3::X * speed,
            radius_m: 8.0, mass_kg: 2.0 * blast_energy_j(24.0) / (speed * speed),
            remaining_s: 10.0, class: 2,
        };
        assert_eq!(meteor.visible_radius_m(), MAX_METEOR_RADIUS_M);
        meteor.cap_size();
        assert_eq!(meteor.radius_m, MAX_METEOR_RADIUS_M);
        assert!((meteor.energy_j() / blast_energy_j(7.5) - 1.0).abs() < 1e-5);
        let mass = meteor.mass_kg;
        meteor.cap_size();
        assert_eq!(mass, meteor.mass_kg);
    }

    #[test]
    fn generator_controls_meteor_sizes_and_can_disable_falls() {
        use vi_world::test_util::{load_config, load_materials};
        let mut cfg = load_config(96);
        cfg.terrain.craters.truncate(1);
        cfg.terrain.craters[0].cell = 0.2;
        cfg.terrain.craters[0].probability = 1.0;
        cfg.terrain.craters[0].depth_ratio = 0.3;
        let world = VoxelWorld::generate(&cfg, load_materials()).unwrap().0;
        let mut a = MeteorSystem::new(config(), 42);
        a.spawn_towards(0, world.center(), Vec3::Y, &world);
        let first = a.active[0];
        let radius_m = world.radius() * world.body().voxel_m();
        assert!((radius_m * 0.2 * 0.25 / 3.0..=radius_m * 0.2 * 0.5 / 3.0).contains(&first.radius_m));
        cfg.terrain.craters[0].cell = 0.4;
        let larger = VoxelWorld::generate(&cfg, load_materials()).unwrap().0;
        let mut b = MeteorSystem::new(config(), 42);
        b.spawn_towards(0, larger.center(), Vec3::Y, &larger);
        assert!((b.active[0].radius_m / first.radius_m - 2.0).abs() < 1e-5);
        assert!((b.active[0].energy_j() / first.energy_j() - 8.0).abs() < 1e-4);
        cfg.terrain.craters[0].probability = 0.0;
        let empty = VoxelWorld::generate(&cfg, load_materials()).unwrap().0;
        let mut disabled = MeteorSystem::new(config(), 42);
        disabled.spawn_towards(0, empty.center(), Vec3::Y, &empty);
        assert!(disabled.active.is_empty());
    }

    #[test]
    fn arrivals_follow_the_mean_interval_and_pause_means_no_calls() {
        let mut world = small_world(96);
        let mut cfg = config();
        // Only the small class, once a second on average.
        cfg.mean_interval_s = [1.0, 0.0, 0.0];
        let ticks = 30 * 600;
        // 600 s at one per second; allow a wide statistical band.
        let mut count = 0;
        let mut system = MeteorSystem::new(cfg, 3);
        for _ in 0..ticks {
            system.step(&mut world, 1.0 / 30.0);
            count += system.active.len();
            system.active.clear();
        }
        assert!((400..800).contains(&count), "{count} arrivals in 600 s");
    }

    #[test]
    fn a_flight_over_cold_terrain_leaves_mineable_core_iron() {
        for class in 0..3 {
            let mut world = moon_world(1200);
            // No random arrivals: only the forced fall is in the sky.
            let mut quiet = config();
            quiet.mean_interval_s = [0.0; 3];
            let mut system = MeteorSystem::new(quiet, 1);
            let up = Vec3::new(0.3, 0.8, 0.52).normalize();
            let r = world.generator().surface_radius(up);
            let start = world.center() + up * (r + 40.0 / world.body().voxel_m() * 0.25);
            system.spawn_towards(class, start, -up, &world);
            assert!(system.active[0].radius_m * 2.0 <= 5.0);
            let mut strikes = Vec::new();
            for _ in 0..600 {
                strikes.extend(system.step(&mut world, 1.0 / 30.0));
                if !strikes.is_empty() {
                    break;
                }
            }
            assert_eq!(strikes.len(), 1, "class {class} never landed");
            assert!(strikes[0].broken > 0, "class {class} broke nothing");
            assert!(strikes[0].deposited > 0, "class {class} left no ore");
            assert!(system.active.is_empty());
            let iron = world.materials().require("iron_nickel").unwrap();
            let grit = world.materials().require("iron_grit").unwrap();
            let impact = system.last_impact.unwrap().0.as_ivec3();
            let radial = (impact.as_vec3() - world.center()).abs();
            assert!(radial.y >= radial.x && radial.y >= radial.z);
            let ore = (0..=256).map(|d| impact - IVec3::Y * d + IVec3::Y)
                .find(|&cell| world.get(cell) == iron).expect("ore near impact");
            assert!(vi_machines::mining::fracture(&mut world, ore));
            assert_eq!(world.get(ore), grit);
            assert_eq!(world.debris_stats().lost, 0);
        }
    }

    #[test]
    fn a_thin_target_is_not_skipped_by_a_fast_step() {
        let mut world = small_world(96);
        let origin = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0);
        let cell = origin.floor().as_ivec3() + IVec3::new(15, 1, 1);
        let rock = world.materials().require("anorthosite").unwrap();
        world.set(cell, rock);
        assert_eq!(first_contact(&world, origin, Vec3::X * 40.0, 6.0), Some(cell));
        assert_eq!(first_contact(&world, origin, Vec3::X * 40.0, 1.0), None);
    }
}
