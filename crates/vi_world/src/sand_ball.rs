//! Coherent portions of loose material: one ballistic body until first contact.
use glam::{IVec3, Vec3};
use vi_core::{CollisionShape, MaterialId, AIR};
use vi_moon::{Cargo, MassProfile};
use crate::{Flight, World};

#[derive(Clone, Debug)]
pub(crate) struct SandBall {
    pub pos: Vec3,
    pub vel: Vec3,
    pub material: MaterialId,
    pub count: u32,
}

impl SandBall {
    fn radius(&self) -> f32 { radius(self.count) }
    fn grains(&self) -> impl Iterator<Item = (Vec3, Vec3, MaterialId)> + '_ {
        // Equal-volume shells, with golden-angle directions; deterministic and O(count).
        let r = (self.radius() - 0.5).max(0.0);
        (0..self.count).map(move |i| {
            let u = (i as f32 + 0.5) / self.count as f32;
            let y = 1.0 - 2.0 * u;
            let angle = i as f32 * 2.399_963_1;
            let side = (1.0 - y * y).max(0.0).sqrt();
            let direction = Vec3::new(side * angle.cos(), y, side * angle.sin());
            let shell = ((i.wrapping_mul(2654435761) as f64 / u32::MAX as f64) as f32).cbrt();
            (self.pos + direction * (r * shell), self.vel, self.material)
        })
    }
}

fn radius(count: u32) -> f32 {
    (count as f32 * 3.0 / (4.0 * std::f32::consts::PI)).cbrt().max(0.5)
}

fn touches(world: &World, center: Vec3, radius: f32, obstacles: &[CollisionShape]) -> bool {
    let lo = (center - Vec3::splat(radius)).floor().as_ivec3();
    let hi = (center + Vec3::splat(radius)).floor().as_ivec3();
    for z in lo.z..=hi.z { for y in lo.y..=hi.y { for x in lo.x..=hi.x {
        let cell = IVec3::new(x, y, z);
        let min = cell.as_vec3();
        if center.clamp(min, min + Vec3::ONE).distance_squared(center) >= radius * radius { continue; }
        if world.in_bounds(cell) && (world.get(cell) != AIR
            || obstacles.iter().any(|s| s.overlaps_cell(cell))) { return true; }
    } } }
    false
}

impl World {
    pub fn sand_ball_radius(&self, count: u32) -> f32 { radius(count) }
    pub fn sand_ball_count(&self) -> usize { self.sand_balls.len() }

    /// The caller transfers exactly `count` voxels of cargo only on success.
    pub fn launch_sand_ball(&mut self, pos: Vec3, material: MaterialId, count: u32, velocity_m_s: Vec3) -> bool {
        if count == 0 || !pos.is_finite() || !velocity_m_s.is_finite()
            || !self.materials().is_granular(material)
            || !self.in_bounds((pos - Vec3::splat(radius(count))).floor().as_ivec3())
            || !self.in_bounds((pos + Vec3::splat(radius(count))).floor().as_ivec3())
            || touches(self, pos, radius(count), &[]) { return false; }
        self.sand_balls.push(SandBall { pos, vel: velocity_m_s / self.body.voxel_m(), material, count });
        self.debris_stats.flying = self.grain_count();
        true
    }

    pub(crate) fn step_sand_balls(&mut self, dt: f32, player: &[CollisionShape], buildings: &[CollisionShape]) {
        let balls = std::mem::take(&mut self.sand_balls);
        for mut ball in balls {
            let before = ball.pos;
            let reach = Vec3::splat(ball.radius() + ball.vel.length() * dt + 1.0);
            let colliders: Vec<_> = player.iter().chain(buildings).copied().filter(|s|
                (s.center() - ball.pos).abs().cmple(s.aabb_half() + reach).all()).collect();
            let obstacles = colliders.as_slice();
            ball.vel += self.gravity_at(ball.pos) / self.body.voxel_m() * dt;
            let travel = ball.vel * dt;
            let steps = (travel.length() / 0.5).ceil().max(1.0) as u32;
            let step = travel / steps as f32;
            let mut hit = touches(self, ball.pos, ball.radius(), obstacles);
            for _ in 0..steps {
                if hit { break; }
                let next = ball.pos + step;
                hit = touches(self, next, ball.radius(), obstacles);
                if !hit { ball.pos = next; }
            }
            if hit {
                // Preserve velocity, momentum and every voxel. Ordinary grain collisions
                // handle the subsequent scattering and settling.
                let grains: Vec<_> = ball.grains().collect();
                self.record_flights(grains.iter().map(|(pos, _, m)| {
                    let corner = *pos - Vec3::splat(0.5);
                    (corner, corner, *m)
                }));
                self.import_grains(&grains);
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
                material: ball.material, age: 0, duration: 1, hides_destination: false, tag: 0, radius: r });
            self.flights_version += 1;
            self.sand_balls.push(ball);
        }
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
            SandBall { pos, vel, material, count }));
        self.debris_stats.flying = self.grain_count();
    }
    pub(crate) fn catch_sand_balls(&mut self, limit: usize,
        accepts: &mut impl FnMut(Vec3, MaterialId) -> bool) -> Vec<(Vec3, MaterialId)> {
        let mut caught = Vec::new();
        for ball in &mut self.sand_balls {
            while ball.count > 0 && caught.len() < limit && accepts(ball.pos, ball.material) {
                caught.push((ball.pos, ball.material));
                ball.count -= 1;
            }
        }
        self.sand_balls.retain(|b| b.count != 0);
        caught
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::small_world;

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
    fn intake_snapshot_and_save_preserve_every_voxel_in_a_ball() {
        let mut world = small_world(96);
        let material = world.materials().require("anorthosite_sand").unwrap();
        let pos = world.center() + Vec3::Y * (world.radius() + 16.0);
        assert!(world.launch_sand_ball(pos, material, 75, Vec3::X));
        assert_eq!(world.simulation_snapshot().grain_count(), 75);
        assert_eq!(world.export_grains().len(), 75);
        assert_eq!(world.catch_grains_where(12, |_| true).len(), 12);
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
    fn blocked_launch_does_not_take_material_and_suit_contact_breaks_the_ball() {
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
        assert_eq!(world.grain_count(), 20);
    }
}
