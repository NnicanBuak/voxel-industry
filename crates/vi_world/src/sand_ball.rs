//! Coherent portions of loose material: one ballistic body until first contact.
//!
//! A portion is a ball of voxels on the integer lattice around its centre: offset `o` belongs to
//! it when `o·o <= d2`. The renderer draws exactly that lattice and, on first contact, every
//! voxel of it continues as a separate grain from the very place it was drawn, so the portion
//! neither changes size nor shape at the moment it breaks.
use glam::{IVec3, Vec3};
use vi_core::noise::{hash3, rand3};
use vi_core::{CollisionShape, MaterialId, AIR};
use vi_moon::{Cargo, MassProfile};
use crate::{Flight, VoxelWorld};

/// Largest portion in voxels; bounds the lattice search and the fragments of one impact.
pub const MAX_PORTION: u32 = 1_000_000;

/// Orders voxels of the same distance from the centre.
const LATTICE_SEED: u32 = 0x5a17_ba11;
/// Share of the tangential speed kept by the fragments of an impact.
const TANGENT_KEEP: f32 = 0.6;
/// Share of the impact speed sent back along the contact normal.
const RESTITUTION: f32 = 0.05;
/// Share of the impact speed that splashes the fragments sideways along the surface.
const SPLASH: f32 = 0.2;
/// Random share of the impact speed added to every fragment.
const SCATTER: f32 = 0.1;

#[derive(Clone, Debug)]
pub(crate) struct SandBall {
    pub pos: Vec3,
    pub vel: Vec3,
    pub material: MaterialId,
    pub count: u32,
    /// Squared radius of the drawn lattice ball, see [`portion_d2`].
    d2: u32,
}

impl SandBall {
    pub fn new(pos: Vec3, vel: Vec3, material: MaterialId, count: u32) -> Self {
        Self { pos, vel, material, count, d2: portion_d2(count) }
    }

    /// Bounding radius in voxels: the lattice's reach plus half a voxel, which is also the
    /// value the renderer receives.
    fn radius(&self) -> f32 { lattice_radius(self.d2) }

    /// Lattice offsets of the portion's voxels, innermost first; exactly `count` of them. The
    /// first `lattice_len(d2)` fill the drawn ball, the rest are the nearest voxels beyond it.
    fn lattice(&self) -> Vec<IVec3> {
        let reach = ((self.d2 + 1) as f32).sqrt().ceil() as i32;
        let mut cells = Vec::new();
        for z in -reach..=reach { for y in -reach..=reach { for x in -reach..=reach {
            let o = IVec3::new(x, y, z);
            if o.length_squared() <= self.d2 as i32 + 1 { cells.push(o); }
        } } }
        cells.sort_unstable_by_key(|o| (o.length_squared(), hash3(*o, LATTICE_SEED)));
        cells.truncate(self.count as usize);
        cells
    }

    /// Voxels as (centre, velocity, material), outermost first: the surface is what a receiver
    /// takes from a portion first.
    fn grains(&self) -> impl Iterator<Item = (Vec3, Vec3, MaterialId)> + '_ {
        self.lattice().into_iter().rev().map(move |o| (self.pos + o.as_vec3(), self.vel, self.material))
    }

    /// Recomputes the drawn ball after the portion lost voxels.
    pub(crate) fn retarget(&mut self) { self.d2 = portion_d2(self.count); }
}

fn isqrt(v: i64) -> i64 {
    let mut r = (v as f64).sqrt() as i64;
    while r * r > v { r -= 1; }
    while (r + 1) * (r + 1) <= v { r += 1; }
    r
}

/// Lattice points `o` with `o·o <= d2`, counted column by column.
fn lattice_len(d2: u32) -> u64 {
    let reach = isqrt(d2 as i64) as i32;
    let mut n = 0;
    for a in -reach..=reach { for b in -reach..=reach {
        let rest = d2 as i64 - (a * a + b * b) as i64;
        if rest >= 0 { n += 2 * isqrt(rest) as u64 + 1; }
    } }
    n
}

/// Largest squared radius whose lattice ball holds no more than `count` voxels. The voxels
/// still missing come from the next shell, so a portion never loses or gains matter.
fn portion_d2(count: u32) -> u32 {
    let count = count.clamp(1, MAX_PORTION) as u64;
    let estimate = (0.75 * count as f64 / std::f64::consts::PI).powf(2.0 / 3.0);
    let (mut lo, mut hi) = (0u32, (estimate * 4.0) as u32 + 16);
    while lattice_len(hi) <= count { hi *= 2; }
    // lattice_len(lo) <= count < lattice_len(hi)
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if lattice_len(mid) <= count { lo = mid } else { hi = mid }
    }
    lo
}

/// Drawn radius: the shader's `radius - 0.5` is `sqrt(d2 + 0.25)`, which includes exactly the
/// lattice points of squared distance `d2` whatever the rounding.
fn lattice_radius(d2: u32) -> f32 { (d2 as f32 + 0.25).sqrt() + 0.5 }

fn radius(count: u32) -> f32 { lattice_radius(portion_d2(count)) }

/// Calls `visit` with every blocked cell the sphere overlaps until it returns `true`.
fn scan_contacts(world: &VoxelWorld, center: Vec3, radius: f32, obstacles: &[CollisionShape],
    visit: &mut impl FnMut(IVec3) -> bool) {
    let lo = (center - Vec3::splat(radius)).floor().as_ivec3();
    let hi = (center + Vec3::splat(radius)).floor().as_ivec3();
    for z in lo.z..=hi.z { for y in lo.y..=hi.y { for x in lo.x..=hi.x {
        let cell = IVec3::new(x, y, z);
        let min = cell.as_vec3();
        if center.clamp(min, min + Vec3::ONE).distance_squared(center) >= radius * radius { continue; }
        if world.in_bounds(cell) && (world.get(cell) != AIR
            || obstacles.iter().any(|s| s.overlaps_cell(cell))) && visit(cell) { return; }
    } } }
}

fn touches(world: &VoxelWorld, center: Vec3, radius: f32, obstacles: &[CollisionShape]) -> bool {
    let mut hit = false;
    scan_contacts(world, center, radius, obstacles, &mut |_| { hit = true; true });
    hit
}

/// Conservative swept-volume broadphase. Only proven air qualifies: archived, dense and
/// unclassified procedural bricks retain the exact voxel sweep. The endpoints are the actual
/// integrated positions, not an independently rounded estimate of the end of the tick.
fn swept_air(world: &VoxelWorld, from: Vec3, to: Vec3, radius: f32) -> bool {
    let brick = IVec3::splat(crate::chunk::BRICK_SIZE);
    let lo = (from.min(to) - Vec3::splat(radius)).floor().as_ivec3() & -brick;
    let hi = (from.max(to) + Vec3::splat(radius)).floor().as_ivec3() & -brick;
    for z in (lo.z..=hi.z).step_by(brick.z as usize) {
        for y in (lo.y..=hi.y).step_by(brick.y as usize) {
            for x in (lo.x..=hi.x).step_by(brick.x as usize) {
                if !matches!(world.brick_view(IVec3::new(x, y, z)), crate::BrickView::Uniform(AIR)) {
                    return false;
                }
            }
        }
    }
    true
}

/// Unit direction from the touched surface towards the sphere, averaged over every contact.
fn contact_normal(world: &VoxelWorld, center: Vec3, radius: f32, obstacles: &[CollisionShape]) -> Option<Vec3> {
    let mut sum = Vec3::ZERO;
    scan_contacts(world, center, radius, obstacles, &mut |cell| {
        sum += (center - (cell.as_vec3() + Vec3::splat(0.5))).normalize_or_zero();
        false
    });
    sum.try_normalize()
}

/// Velocity of one fragment (voxels/s). The portion hits a surface with normal `n`: the
/// fragments keep most of the sliding speed, lose the speed into the surface, and the energy of
/// that lost speed splashes them outwards along it, with a little randomness.
fn fragment_velocity(ball_vel: Vec3, n: Vec3, offset: IVec3) -> Vec3 {
    let into = (-ball_vel.dot(n)).max(0.0);
    let tangent = ball_vel - n * ball_vel.dot(n);
    let radial = offset.as_vec3().normalize_or_zero();
    let outward = radial - n * radial.dot(n);
    let scatter = (rand3(offset, LATTICE_SEED ^ 0x77) - Vec3::splat(0.5)) * 2.0;
    tangent * TANGENT_KEEP + n * (into * RESTITUTION) + outward * (into * SPLASH) + scatter * (into * SCATTER)
}

impl VoxelWorld {
    pub fn sand_ball_radius(&self, count: u32) -> f32 { radius(count) }
    pub fn sand_ball_count(&self) -> usize { self.sand_balls.len() }

    /// The caller transfers exactly `count` voxels of cargo only on success.
    pub fn launch_sand_ball(&mut self, pos: Vec3, material: MaterialId, count: u32, velocity_m_s: Vec3) -> bool {
        if count == 0 || count > MAX_PORTION || !pos.is_finite() || !velocity_m_s.is_finite()
            || !self.materials().is_granular(material)
            || !self.in_bounds((pos - Vec3::splat(radius(count))).floor().as_ivec3())
            || !self.in_bounds((pos + Vec3::splat(radius(count))).floor().as_ivec3())
            || touches(self, pos, radius(count), &[]) { return false; }
        self.sand_balls.push(SandBall::new(pos, velocity_m_s / self.body.voxel_m(), material, count));
        self.debris_stats.flying = self.grain_count();
        true
    }

    pub(crate) fn step_sand_balls(&mut self, dt: f32,
        ball_obstacles: &[CollisionShape], buildings: &[CollisionShape]) {
        let balls = std::mem::take(&mut self.sand_balls);
        for mut ball in balls {
            let before = ball.pos;
            let reach = Vec3::splat(ball.radius() + ball.vel.length() * dt + 1.0);
            let colliders: Vec<_> = ball_obstacles.iter().chain(buildings).copied().filter(|s|
                (s.center() - ball.pos).abs().cmple(s.aabb_half() + reach).all()).collect();
            let obstacles = colliders.as_slice();
            ball.vel += self.gravity_at(ball.pos) / self.body.voxel_m() * dt;
            let travel = ball.vel * dt;
            let steps = (travel.length() / 0.5).ceil().max(1.0) as u32;
            let step = travel / steps as f32;
            let radius = ball.radius();
            // Only terrain and world geometry may fragment a portion. Player contacts
            // must not unleash potentially thousands of grains in a single simulation tick.
            // High-speed balls otherwise scan every voxel in their volume at every half-voxel
            // step. Skip that work only when the entire swept AABB is proven air and there
            // are no candidate model colliders. Preserve the exact repeated-add integration.
            let end = (0..steps).fold(ball.pos, |pos, _| pos + step);
            let mut contact = None;
            if obstacles.is_empty() && swept_air(self, ball.pos, end, radius) {
                ball.pos = end;
            } else {
                contact = touches(self, ball.pos, radius, obstacles).then_some(ball.pos);
                for _ in 0..steps {
                    if contact.is_some() { break; }
                    let next = ball.pos + step;
                    if touches(self, next, radius, obstacles) {
                        contact = Some(next);
                    } else {
                        ball.pos = next;
                    }
                }
            }
            if let Some(at) = contact {
                let normal = contact_normal(self, at, radius, obstacles)
                    .or_else(|| (-ball.vel).try_normalize()).unwrap_or(Vec3::Y);
                self.fragment_ball(ball, normal, dt);
                continue;
            }
            if !self.in_bounds(ball.pos.floor().as_ivec3()) {
                let kg = self.ball_mass(&ball);
                self.body.ship(Cargo { position: ball.pos, mass_kg: kg }, ball.vel * self.body.voxel_m());
                self.debris_stats.escaped += ball.count as u64;
                continue;
            }
            let r = ball.radius();
            self.flights.push(Flight { from: before - Vec3::splat(r), to: ball.pos - Vec3::splat(r),
                material: ball.material, age: 0, duration: 1, hides_destination: false, tag: 0, radius: r, source_normal: Vec3::ZERO });
            self.flights_version += 1;
            self.sand_balls.push(ball);
        }
    }

    /// Breaks the body into independently integrated voxels, each starting where the renderer
    /// drew it. `normal` points from the touched surface to the portion.
    fn fragment_ball(&mut self, ball: SandBall, normal: Vec3, dt: f32) {
        self.import_grain_burst(ball.material, ball.count as usize, dt, ball.lattice().into_iter().map(|offset| {
            (ball.pos + offset.as_vec3(), fragment_velocity(ball.vel, normal, offset))
        }));
    }

    fn ball_mass(&self, ball: &SandBall) -> f64 {
        MassProfile::kg((self.body.voxel_m() as f64).powi(3) * ball.count as f64,
            self.materials().get(ball.material).density)
    }
    pub(crate) fn sand_ball_cargo(&self) -> Vec<Cargo> {
        self.sand_balls.iter().map(|b| Cargo { position: b.pos, mass_kg: self.ball_mass(b) }).collect()
    }
    pub(crate) fn sand_ball_kinetics(&self) -> (f64, f64, f64) {
        self.sand_balls.iter().fold((0.0, 0.0, 0.0), |(m, e, p), b| {
            let kg = self.ball_mass(b);
            let speed = b.vel.length() as f64 * self.body.voxel_m() as f64;
            (m + kg, e + 0.5 * kg * speed * speed, p + kg * speed)
        })
    }
    pub(crate) fn export_ball_grains(&self) -> Vec<(Vec3, Vec3, MaterialId)> {
        self.sand_balls.iter().flat_map(|b| b.grains()).collect()
    }
    /// Coherent bodies persist through saving without breaking or settling early.
    pub fn export_sand_balls(&self) -> Vec<(Vec3, Vec3, MaterialId, u32)> {
        self.sand_balls.iter().map(|b| (b.pos, b.vel, b.material, b.count)).collect()
    }
    pub fn import_sand_balls(&mut self, balls: &[(Vec3, Vec3, MaterialId, u32)]) {
        self.sand_balls.extend(balls.iter().map(|&(pos, vel, material, count)|
            SandBall::new(pos, vel, material, count)));
        self.debris_stats.flying = self.grain_count();
    }
    pub(crate) fn catch_sand_balls(&mut self, limit: usize,
        accepts: &mut impl FnMut(Vec3, MaterialId) -> bool) -> Vec<(Vec3, MaterialId)> {
        let mut caught = Vec::new();
        for ball in &mut self.sand_balls {
            if caught.len() >= limit { break; }
            // Test the intake before expanding and sorting the potentially huge lattice.
            // The acceptance predicate may track intake capacity, so use its first accepted
            // slot for the first voxel rather than evaluating it twice.
            if ball.count == 0 || !accepts(ball.pos, ball.material) { continue; }
            let before = caught.len();
            // Keep the portion's spatial distribution: a receiver animates the individual
            // grains from the ball instead of collapsing every visible voxel to its centre.
            for (i, (position, _, material)) in ball.grains().enumerate() {
                if caught.len() >= limit || (i != 0 && !accepts(ball.pos, material)) { break; }
                caught.push((position, material));
            }
            ball.count -= (caught.len() - before) as u32;
            if caught.len() != before { ball.retarget(); }
        }
        self.sand_balls.retain(|b| b.count != 0);
        caught
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::small_world;
    use glam::Vec2;

    #[test]
    fn portion_stays_one_body_then_breaks_on_first_contact_without_losing_mass() {
        let mut world = small_world(96);
        let material = world.materials().require("anorthosite_sand").unwrap();
        let pos = world.center() + Vec3::Y * (world.radius() + 16.0);
        assert!(world.launch_sand_ball(pos, material, 100, Vec3::ZERO));
        let mass = world.debris_cargo().iter().map(|c| c.mass_kg).sum::<f64>();
        world.step_debris(1.0 / 30.0);
        assert_eq!(world.sand_ball_count(), 1);
        assert_eq!(world.grains.len(), 0);
        assert_eq!(world.grain_count(), 100);
        assert_eq!(world.flights().len(), 1, "one sphere must use one instance");
        assert!(world.flights()[0].radius > 0.0);
        // A wall touching the side of the sphere must count, even when its centre is in air.
        let ball = world.sand_balls[0].clone();
        let wall = (ball.pos + Vec3::X * (ball.radius() - 0.1)).floor().as_ivec3();
        let rock = world.materials().require("anorthosite").unwrap();
        world.set(wall, rock);
        world.advance_flights();
        world.step_debris(1.0 / 30.0);
        assert_eq!(world.sand_ball_count(), 0);
        assert_eq!(world.grain_count() as u64 + world.debris_stats().landed, 100);
        let kg_per_voxel = MassProfile::kg((world.body.voxel_m() as f64).powi(3), world.materials().get(material).density);
        let after = world.debris_cargo().iter().map(|c| c.mass_kg).sum::<f64>()
            + world.debris_stats().landed as f64 * kg_per_voxel;
        assert!((after - mass).abs() < 1e-6);
    }

    #[test]
    fn burst_streams_exact_lattice_and_flights_without_intermediate_particle_arrays() {
        let mut actual=small_world(96);
        let mut reference=actual.simulation_snapshot();
        let material=actual.materials().require("regolith").unwrap();
        let pos=actual.center()+Vec3::Y*(actual.radius()+30.0);
        let count=8192u32;let dt=1.0/30.0;let normal=Vec3::Y;
        let ball=SandBall::new(pos,Vec3::new(40.0,-160.0,7.0),material,count);
        let begin=std::time::Instant::now();
        let fragments:Vec<_>=ball.lattice().into_iter().map(|offset| {
            let pos=ball.pos+offset.as_vec3();let velocity=fragment_velocity(ball.vel,normal,offset);let corner=pos-Vec3::splat(0.5);
            (corner,corner+velocity*dt,pos,velocity)
        }).collect();
        reference.record_flights(fragments.iter().map(|(from,to,_,_)|(*from,*to,material,Vec3::ZERO)));
        let old_tuple_bytes=std::mem::size_of_val(fragments.as_slice());
        let grains:Vec<_>=fragments.into_iter().map(|(_,_,p,v)|(p,v,material)).collect();
        let legacy_temp_bytes=old_tuple_bytes+std::mem::size_of_val(grains.as_slice());
        reference.import_grains(&grains);
        let old_ms=begin.elapsed().as_secs_f64()*1000.0;
        let begin=std::time::Instant::now();actual.fragment_ball(ball,normal,dt);let new_ms=begin.elapsed().as_secs_f64()*1000.0;
        assert_eq!(actual.export_individual_grains(),reference.export_individual_grains());
        assert_eq!(actual.grain_count(),count as usize);assert_eq!(actual.flights().len(),count as usize);
        assert_eq!(actual.flights_version(),reference.flights_version());
        for (a,b) in actual.flights().iter().zip(reference.flights()) {
            assert_eq!((a.from,a.to,a.material,a.age,a.duration,a.hides_destination,a.tag,a.radius,a.source_normal),
                (b.from,b.to,b.material,b.age,b.duration,b.hides_destination,b.tag,b.radius,b.source_normal));
        }
        assert_eq!(actual.debris_kinetics(),reference.debris_kinetics());
        eprintln!("{count} grain burst: eliminated {legacy_temp_bytes} bytes of intermediate tuples (lattice, final grains and flights unchanged); {old_ms:.2}->{new_ms:.2} ms isolated");
    }

    #[test]
    fn airborne_intake_shrinks_a_large_portion_by_reserved_count_once() {
        let mut world=small_world(96);
        let material=world.materials().require("regolith").unwrap();
        let pos=world.center()+Vec3::Y*(world.radius()+30.0);
        world.import_sand_balls(&[(pos,Vec3::ZERO,material,100_000)]);
        let mut visibility=0;let mut reserved=0;
        let caught=world.catch_airborne_intake(20,|_,p|{visibility+=1;assert_eq!(p,pos);true},|m|{assert_eq!(m,material);if reserved==7{false}else{reserved+=1;true}});
        assert_eq!(visibility,1);assert_eq!(caught,vec![(pos,material);7]);
        assert_eq!(world.export_sand_balls()[0].3,99_993);assert_eq!(world.grain_count(),99_993);
        assert!(world.catch_airborne_intake(20,|_,_|false,|_|panic!("occluded material reserved")).is_empty());
        assert_eq!(world.grain_count(),99_993);
    }

    #[test]
    fn intake_snapshot_and_save_preserve_every_voxel_in_a_ball() {
        let mut world = small_world(96);
        let material = world.materials().require("anorthosite_sand").unwrap();
        let pos = world.center() + Vec3::Y * (world.radius() + 16.0);
        assert!(world.launch_sand_ball(pos, material, 75, Vec3::X));
        assert_eq!(world.simulation_snapshot().grain_count(), 75);
        assert_eq!(world.export_grains().len(), 75);
        let caught = world.catch_grains_where(12, |_| true);
        assert_eq!(caught.len(), 12);
        assert!(caught.iter().any(|(position, _)| position.distance_squared(caught[0].0) > 0.01),
            "the intake animation must start from distinct grains of the ball");
        assert_eq!(world.grain_count(), 63);
        assert_eq!(world.sand_ball_count(), 1);
        let landed = world.settle_grains_now();
        assert_eq!(world.sand_ball_count(), 1, "saving must not break an airborne portion");
        assert_eq!(landed, 0);
        let mut restored = small_world(96);
        restored.import_sand_balls(&world.export_sand_balls());
        assert_eq!(restored.sand_ball_count(), 1);
        assert_eq!(restored.grain_count(), 63);
    }

    #[test]
    fn rejecting_and_full_intakes_do_not_consume_or_double_check_portions() {
        let mut world = small_world(96);
        let material = world.materials().require("anorthosite_sand").unwrap();
        let pos = world.center() + Vec3::Y * (world.radius() + 16.0);
        assert!(world.launch_sand_ball(pos, material, 100, Vec3::ZERO));
        assert!(world.launch_sand_ball(pos + Vec3::X * 5.0, material, 100, Vec3::ZERO));
        let mut calls = 0;
        assert!(world.catch_grains_matching(0, |_, _| { calls += 1; true }).is_empty());
        assert_eq!(calls, 0);
        assert!(world.catch_grains_matching(10, |_, _| { calls += 1; false }).is_empty());
        assert_eq!(calls, 2, "one rejection per coherent body");
        calls = 0;
        assert_eq!(world.catch_grains_matching(12, |_, _| { calls += 1; true }).len(), 12);
        assert_eq!(calls, 12, "each accepted voxel consumes exactly one intake slot");
        assert_eq!(world.grain_count(), 188);
        assert_eq!(world.sand_ball_count(), 2);
    }

    #[test]
    fn fast_portion_hits_model_geometry_and_fragments_stay_outside_it() {
        let mut world = small_world(96);
        let material = world.materials().require("anorthosite_sand").unwrap();
        let pos = world.center() + Vec3::Y * (world.radius() + 16.0);
        let collider = CollisionShape::Box(vi_core::OrientedBox {
            center: pos + Vec3::X * 6.0, half: Vec3::new(1.0, 8.0, 8.0),
            axes: [Vec3::X, Vec3::Y, Vec3::Z],
        });
        assert!(world.launch_sand_ball(pos, material, 100, Vec3::X * 30.0));
        world.step_debris_with_contacts(0.1, &[], &[collider]);
        assert_eq!(world.sand_ball_count(), 0, "sweep must hit a thin model wall");
        for _ in 0..5 { world.step_debris_with_contacts(1.0 / 30.0, &[], &[collider]); }
        assert_eq!(world.grain_count() as u64 + world.debris_stats().landed, 100);
        let min = (pos + Vec3::new(5.0, -7.0, -7.0)).floor().as_ivec3();
        for z in 0..14 { for y in 0..14 { for x in 0..2 {
            let cell = min + IVec3::new(x, y, z);
            if collider.overlaps_cell(cell) { assert_ne!(world.get(cell), material); }
        } } }
    }

    #[test]
    fn every_portion_is_an_exact_lattice_ball_with_exactly_its_voxels() {
        let material = 1;
        let mut last_radius = 0.0;
        for count in [1u32, 2, 6, 7, 8, 27, 100, 1200, 5000] {
            let ball = SandBall::new(Vec3::ZERO, Vec3::ZERO, material, count);
            let lattice = ball.lattice();
            assert_eq!(lattice.len() as u32, count, "count {count}");
            let distinct: std::collections::HashSet<_> = lattice.iter().collect();
            assert_eq!(distinct.len(), lattice.len(), "voxels of one portion never overlap");
            // The drawn ball is a prefix of the lattice: everything it shows is a real voxel.
            let drawn = lattice_len(ball.d2) as usize;
            assert!(drawn <= lattice.len() && lattice[..drawn].iter().all(|o| o.length_squared() <= ball.d2 as i32));
            assert!(lattice[drawn..].iter().all(|o| o.length_squared() > ball.d2 as i32));
            if count >= 100 { assert!((lattice.len() - drawn) as f32 <= 0.08 * count as f32, "drawn {drawn} of {count}"); }
            assert!(ball.radius() >= last_radius);
            last_radius = ball.radius();
        }
        assert_eq!(radius(1), 1.0, "one voxel is a single drawn cube");
    }

    #[test]
    fn fragments_lose_the_speed_into_the_surface_and_splash_along_it() {
        let normal = Vec3::Y;
        let incoming = Vec3::new(3.0, -8.0, 0.0);
        let mut sideways = 0.0;
        let mut count = 0.0;
        for offset in (0..400).map(|i| IVec3::new(i % 7 - 3, i / 7 % 7 - 3, i / 49 % 7 - 3)) {
            let v = fragment_velocity(incoming, normal, offset);
            assert!(v.y > -0.16 * 8.0, "{offset}: still dives into the surface at {}", v.y);
            sideways += Vec2::new(v.x, v.z).distance(Vec2::new(3.0 * TANGENT_KEEP, 0.0));
            count += 1.0;
        }
        assert!(sideways / count > 1.0, "fragments must spread out along the surface");
    }

    #[test]
    fn blocked_launch_does_not_take_material_and_explicit_obstacle_breaks_the_ball() {
        let mut world = small_world(96);
        let material = world.materials().require("anorthosite_sand").unwrap();
        let pos = world.center() + Vec3::Y * (world.radius() + 16.0);
        let rock = world.materials().require("anorthosite").unwrap();
        let cell = pos.floor().as_ivec3();
        world.set(cell, rock);
        assert!(!world.launch_sand_ball(pos, material, 20, Vec3::ZERO));
        assert_eq!(world.grain_count(), 0);
        world.set(cell, AIR);
        assert!(world.launch_sand_ball(pos, material, 20, Vec3::ZERO));
        let collider = vi_core::OrientedBox { center: pos, half: Vec3::ONE,
            axes: [Vec3::X, Vec3::Y, Vec3::Z] };
        world.step_debris_with_obstacles(1.0 / 30.0, &[CollisionShape::Box(collider)]);
        assert_eq!(world.sand_ball_count(), 0);
        assert_eq!(world.grain_count(), 20, "the full portion becomes independently simulated voxels");
    }

    #[test]
    fn swept_air_fast_path_matches_exact_high_speed_integration_and_thin_wall_impact() {
        let mut world = small_world(96);
        let material = world.materials().require("anorthosite_sand").unwrap();
        let pos = world.center() + Vec3::Y * (world.radius() + 80.0);
        assert!(world.launch_sand_ball(pos, material, 1200, Vec3::X * 32.0));
        let radius = world.sand_ball_radius(1200);
        assert!(swept_air(&world, pos, pos + Vec3::X * 12.0, radius));
        let mut exact = world.simulation_snapshot();
        // Force the exact path via a non-intersecting model collider within broadphase reach.
        let obstacle = CollisionShape::Box(vi_core::OrientedBox {
            center: pos + Vec3::Z * (radius + 5.0), half: Vec3::ONE,
            axes: [Vec3::X, Vec3::Y, Vec3::Z],
        });
        world.step_debris(1.0 / 30.0);
        exact.step_debris_with_contacts(1.0 / 30.0, &[], &[obstacle]);
        assert_eq!(world.export_sand_balls(), exact.export_sand_balls());
        let ball = world.sand_balls[0].clone();
        let rock = world.materials().require("anorthosite").unwrap();
        let wall = (ball.pos + Vec3::X * (radius + 3.0)).floor().as_ivec3();
        world.set(wall, rock);
        assert!(!swept_air(&world, ball.pos, ball.pos + Vec3::X * 12.0, radius));
        world.step_debris(1.0 / 30.0);
        assert_eq!(world.sand_ball_count(), 0, "thin terrain must still be hit at full speed");
        assert_eq!(world.grain_count(), 1200);
    }

    #[test]
    fn overlapping_shooter_and_guest_do_not_fragment_or_change_ball_trajectory() {
        let mut world = small_world(96);
        let material = world.materials().require("anorthosite_sand").unwrap();
        let pos = world.center() + Vec3::Y * (world.radius() + 16.0);
        let shooter = vi_core::OrientedCapsule { center: pos, axis: Vec3::Y, radius: 2.0, half_segment: 5.0 };
        let guest = vi_core::OrientedCapsule { center: pos + Vec3::X * 8.0, axis: Vec3::Y, radius: 2.0, half_segment: 5.0 };
        assert!(world.launch_sand_ball(pos, material, 100, Vec3::X * 3.0));
        let mut no_players = world.simulation_snapshot();
        for _ in 0..12 {
            no_players.step_debris_with_all_ball_contacts(1.0 / 30.0, &[], &[]);
            world.step_debris_with_all_ball_contacts(1.0 / 30.0, &[shooter, guest], &[]);
            assert_eq!(world.sand_ball_count(), 1);
            assert_eq!(world.grains.len(), 0);
            assert_eq!(world.grain_count(), 100);
            assert_eq!(world.export_sand_balls(), no_players.export_sand_balls());
        }
        // The same portion travels through the guest, not just near its capsule.
        let ball = world.sand_balls[0].clone();
        assert!(ball.pos.x > guest.center.x);
        // The very same portion must still break on actual world/model geometry.
        let rock = world.materials().require("anorthosite").unwrap();
        world.set((ball.pos + Vec3::X * (ball.radius() - 0.1)).floor().as_ivec3(), rock);
        world.step_debris_with_all_ball_contacts(1.0 / 30.0, &[shooter, guest], &[]);
        assert_eq!(world.sand_ball_count(), 0);
        assert_eq!(world.grain_count(), 100);
    }
}
