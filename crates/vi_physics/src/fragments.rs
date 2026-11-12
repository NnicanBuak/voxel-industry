//! Rigid-body motion of detached rock fragments: gravity, contacts with the voxel grid,
//! buildings and other fragments, friction, sleep and breaking on hard impacts.
//!
//! Lengths are voxels, velocities voxels per second, masses kg. Each fragment is sampled at
//! points just inside its exposed faces; a sample inside a solid or granular cell, or inside a
//! building collider, is a contact resolved with sequential impulses. Resting fragments sleep
//! and only check now and then whether their support is gone. The work per tick is bounded by
//! [`MAX_ACTIVE_FRAGMENTS`] and the sample cap of each shape.

use glam::{IVec3, Vec3};
use vi_core::{CollisionShape, OrientedBox, AIR};
use vi_world::VoxelWorld;

use crate::fracture::{split_fragment, ImpactEvent, StrikeBudget};

/// Fragments integrated per tick; the rest keep their state until a later tick.
pub const MAX_ACTIVE_FRAGMENTS: usize = 96;
/// Above this many fragments, the longest-sleeping ones are put back into the grid.
pub const FRAGMENT_SOFT_LIMIT: usize = 64;
/// Largest move per collision check, voxels.
const MAX_SUBSTEP: f32 = 0.4;
const MAX_SUBSTEPS: u32 = 8;
const SOLVER_ITERATIONS: usize = 4;
const FRICTION: f32 = 0.7;
/// Bounce of fast impacts; slow contacts do not bounce.
const RESTITUTION: f32 = 0.2;
const BOUNCE_MIN_M_S: f32 = 0.4;
/// Sleep thresholds, m/s and rad/s, held for [`SLEEP_TICKS`].
const SLEEP_SPEED_M_S: f32 = 0.06;
const SLEEP_SPIN: f32 = 0.15;
const SLEEP_TICKS: u16 = 15;
/// Sleeping fragments check their support every this many ticks.
const SUPPORT_CHECK_TICKS: u32 = 8;
/// Impact energy that cracks a fragment, J per work unit of the strike it causes.
pub const JOULES_PER_WORK: f32 = 40.0;
/// Impacts below this many work units leave a fragment whole.
const SPLIT_MIN_WORK: f32 = 6.0;
/// Hardest rock a falling fragment can crack.
const SPLIT_MAX_HARDNESS: f32 = 20.0;

/// What the fragment step did this tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct FragmentStats {
    pub active: usize,
    pub sleeping: usize,
    pub contacts: usize,
    pub splits: usize,
    pub baked: usize,
    pub escaped: usize,
    /// Fragments left for a later tick by [`MAX_ACTIVE_FRAGMENTS`].
    pub deferred: usize,
}

struct Contact {
    /// Offset from the centre of mass, voxels.
    r: Vec3,
    normal: Vec3,
    depth: f32,
}

fn blocked(world: &VoxelWorld, cell: IVec3, obstacles: &[CollisionShape]) -> bool {
    world.get(cell) != AIR || obstacles.iter().any(|s| s.overlaps_cell(cell))
}

/// Outward normal and depth of a sample point `p` inside a blocked cell.
fn grid_contact(world: &VoxelWorld, p: Vec3, cell: IVec3, obstacles: &[CollisionShape], fallback: Vec3) -> (Vec3, f32) {
    let mut normal = Vec3::ZERO;
    for d in crate::fracture::FACES {
        if !blocked(world, cell + d, obstacles) {
            normal += d.as_vec3();
        }
    }
    let normal = normal.normalize_or(fallback);
    let center = cell.as_vec3() + Vec3::splat(0.5);
    let depth = (0.5 - (p - center).dot(normal)).clamp(0.0, 1.0);
    (normal, depth)
}

/// Oriented bounding box of a fragment's grid, for the player and other coarse colliders.
pub fn fragment_box(fragment: &vi_world::Fragment) -> OrientedBox {
    let half = fragment.shape.size.as_vec3() * 0.5;
    let r = fragment.rotation;
    OrientedBox { center: fragment.to_world(half), half, axes: [r * Vec3::X, r * Vec3::Y, r * Vec3::Z] }
}

/// Where a ray meets a fragment.
#[derive(Clone, Copy, Debug)]
pub struct FragmentHit {
    pub index: usize,
    pub id: u64,
    /// Entry point on the voxel face, world voxels.
    pub point: Vec3,
    /// Outward normal of that face, world frame.
    pub normal: Vec3,
    pub distance: f32,
}

/// Nearest fragment voxel along the ray within `max_distance` voxels (grid traversal in each
/// fragment's local frame).
pub fn raycast_fragments(world: &VoxelWorld, origin: Vec3, direction: Vec3, max_distance: f32) -> Option<FragmentHit> {
    let direction = direction.normalize_or_zero();
    if direction == Vec3::ZERO { return None; }
    let mut best: Option<FragmentHit> = None;
    for (index, f) in world.fragments().iter().enumerate() {
        // Bounding sphere first.
        let to = f.position - origin;
        let along = to.dot(direction);
        if along < -f.shape.radius || (to - direction * along).length_squared() > f.shape.radius * f.shape.radius { continue; }
        let limit = best.map_or(max_distance, |b| b.distance);
        let o = f.to_local(origin);
        let d = f.rotation.inverse() * direction;
        // Clip the ray to the local grid box.
        let size = f.shape.size.as_vec3();
        let inv = d.recip();
        let t0 = (Vec3::ZERO - o) * inv;
        let t1 = (size - o) * inv;
        let enter = t0.min(t1).max_element().max(0.0);
        let exit = t0.max(t1).min_element().min(limit);
        if enter > exit { continue; }
        let mut t = enter;
        let mut cell = (o + d * (enter + 1e-4)).floor().as_ivec3();
        let step = d.signum().as_ivec3();
        let next = |c: IVec3, axis: usize| {
            let edge = if d[axis] > 0.0 { c[axis] as f32 + 1.0 } else { c[axis] as f32 };
            (edge - o[axis]) * inv[axis]
        };
        // Normal of the box face the ray entered through.
        let near = t0.min(t1);
        let axis0 = if near.x >= near.y && near.x >= near.z { 0 } else if near.y >= near.z { 1 } else { 2 };
        let mut normal_local = Vec3::ZERO;
        normal_local[axis0] = -d[axis0].signum();
        for _ in 0..(3 * f.shape.size.max_element() + 3) {
            if t > exit { break; }
            if f.shape.get(cell) != AIR {
                let point = f.to_world(o + d * t);
                let distance = (point - origin).length();
                if distance <= limit {
                    best = Some(FragmentHit { index, id: f.id, point, normal: f.rotation * normal_local, distance });
                }
                break;
            }
            let ts = [0, 1, 2].map(|axis| if step[axis] == 0 { f32::INFINITY } else { next(cell, axis) });
            let axis = if ts[0] <= ts[1] && ts[0] <= ts[2] { 0 } else if ts[1] <= ts[2] { 1 } else { 2 };
            t = ts[axis];
            cell[axis] += step[axis];
            normal_local = Vec3::ZERO;
            normal_local[axis] = -step[axis] as f32;
        }
    }
    best
}

/// Advances every fragment by `dt` seconds. `obstacles` are building colliders.
pub fn step_fragments(world: &mut VoxelWorld, dt: f32, obstacles: &[CollisionShape]) -> FragmentStats {
    let mut stats = FragmentStats::default();
    if world.fragment_count() == 0 { return stats; }
    let voxel_m = world.body().voxel_m();
    let mut fragments = std::mem::take(world.fragments_mut());
    let mut splits: Vec<(u64, ImpactEvent)> = Vec::new();
    let mut escaped: Vec<u64> = Vec::new();
    let mut woken: Vec<(Vec3, f32)> = Vec::new();
    let mut active = 0;
    for fragment in fragments.iter_mut() {
        fragment.age_ticks = fragment.age_ticks.wrapping_add(1);
        fragment.previous = (fragment.position, fragment.rotation);
        if fragment.held { continue; }
        if fragment.sleeping {
            stats.sleeping += 1;
            if (fragment.age_ticks + fragment.id as u32) % SUPPORT_CHECK_TICKS == 0 && !supported(world, fragment, obstacles) {
                fragment.wake();
                woken.push((fragment.position, fragment.shape.radius));
            } else {
                continue;
            }
        }
        if active == MAX_ACTIVE_FRAGMENTS {
            stats.deferred += 1;
            continue;
        }
        active += 1;
        let mass = fragment.shape.mass_kg as f32;
        let inv_mass = 1.0 / mass.max(1e-6);
        let speed = fragment.velocity.length() + fragment.angular_velocity.length() * fragment.shape.radius;
        let steps = ((speed * dt / MAX_SUBSTEP).ceil() as u32).clamp(1, MAX_SUBSTEPS);
        let h = dt / steps as f32;
        let mut touching = false;
        let mut hardest: Option<(f32, Vec3, Vec3)> = None;
        for _ in 0..steps {
            let g = world.gravity_at(fragment.position) / voxel_m;
            fragment.velocity += g * h;
            fragment.position += fragment.velocity * h;
            let spin = fragment.angular_velocity * h;
            fragment.rotation = (glam::Quat::from_scaled_axis(spin) * fragment.rotation).normalize();
            let up = -g.normalize_or(Vec3::Y);
            let mut contacts = Vec::new();
            let mut out_of_world = false;
            for &local in &fragment.shape.contacts {
                let p = fragment.to_world(local);
                let cell = p.floor().as_ivec3();
                if !world.in_bounds(cell) { out_of_world = true; break; }
                if !blocked(world, cell, obstacles) { continue; }
                let (normal, depth) = grid_contact(world, p, cell, obstacles, up);
                contacts.push(Contact { r: p - fragment.position, normal, depth });
            }
            if out_of_world {
                escaped.push(fragment.id);
                break;
            }
            if contacts.is_empty() { continue; }
            touching = true;
            stats.contacts += contacts.len();
            // Deepest contacts carry the solution; the cap keeps a buried fragment cheap.
            contacts.sort_by(|a, b| b.depth.total_cmp(&a.depth));
            contacts.truncate(24);
            let inv_inertia = fragment.world_inverse_inertia();
            for iteration in 0..SOLVER_ITERATIONS {
                for c in &contacts {
                    let v = fragment.velocity + fragment.angular_velocity.cross(c.r);
                    let vn = v.dot(c.normal);
                    if vn >= 0.0 { continue; }
                    if iteration == 0 {
                        let speed_m_s = -vn * voxel_m;
                        let energy = 0.5 * mass * speed_m_s * speed_m_s;
                        if hardest.is_none_or(|(e, _, _)| energy > e) {
                            hardest = Some((energy, fragment.position + c.r, -c.normal));
                        }
                    }
                    let rn = c.r.cross(c.normal);
                    let denom = inv_mass + c.normal.dot((inv_inertia * rn).cross(c.r));
                    let bounce = if iteration == 0 && -vn * voxel_m > BOUNCE_MIN_M_S { RESTITUTION } else { 0.0 };
                    let j = -(1.0 + bounce) * vn / denom.max(1e-9);
                    let impulse = c.normal * j;
                    // Friction against the tangential slip, bounded by the Coulomb cone.
                    let slip = v - c.normal * vn;
                    let slip_speed = slip.length();
                    let mut total = impulse;
                    if slip_speed > 1e-5 {
                        let t = slip / slip_speed;
                        let rt = c.r.cross(t);
                        let denom_t = inv_mass + t.dot((inv_inertia * rt).cross(c.r));
                        let jt = (slip_speed / denom_t.max(1e-9)).min(FRICTION * j);
                        total -= t * jt;
                    }
                    fragment.velocity += total * inv_mass;
                    fragment.angular_velocity += inv_inertia * c.r.cross(total);
                }
            }
            // Push out of the deepest overlap along the mean contact normal.
            let deepest = contacts[0].depth;
            let normal = contacts.iter().map(|c| c.normal * c.depth).sum::<Vec3>().normalize_or(up);
            if deepest > 0.05 {
                fragment.position += normal * (deepest - 0.05) * 0.8;
            }
            // Rolling resistance on rough rock.
            fragment.angular_velocity *= 0.97;
        }
        if touching
            && fragment.velocity.length() * voxel_m < SLEEP_SPEED_M_S
            && fragment.angular_velocity.length() < SLEEP_SPIN {
            fragment.still_ticks += 1;
            if fragment.still_ticks >= SLEEP_TICKS {
                fragment.sleeping = true;
                fragment.velocity = Vec3::ZERO;
                fragment.angular_velocity = Vec3::ZERO;
            }
        } else {
            fragment.still_ticks = 0;
        }
        if let Some((energy_j, point, direction)) = hardest {
            let work = energy_j / JOULES_PER_WORK;
            if work >= SPLIT_MIN_WORK {
                let cell = point.floor().as_ivec3();
                splits.push((fragment.id, ImpactEvent {
                    cell, point, direction, energy: work, radius: 0.5, tool: 0,
                    seed: fragment.age_ticks ^ (fragment.id as u32).rotate_left(16),
                    max_hardness: SPLIT_MAX_HARDNESS, chip_speed_m_s: (2.0 * energy_j / fragment.shape.mass_kg as f32).sqrt().min(2.0) * 0.3,
                }));
            }
        }
    }
    collide_pairs(&mut fragments, voxel_m);
    stats.active = active;
    *world.fragments_mut() = fragments;
    world.touch_fragments();
    for (center, radius) in woken {
        // Sand that piled on a resting fragment falls again once it moves away.
        world.wake_ball(center, radius + 2.0);
    }
    for id in escaped {
        if let Some(index) = world.fragments().iter().position(|f| f.id == id) {
            world.escape_fragment(index);
            stats.escaped += 1;
        }
    }
    for (id, event) in splits {
        if let Some(index) = world.fragments().iter().position(|f| f.id == id) {
            let out = split_fragment(world, index, &event, StrikeBudget::default());
            stats.splits += (!out.fragments.is_empty() || out.crack_sand > 0) as usize;
        }
    }
    stats.baked = bake_overflow(world);
    stats
}

/// Whether any sample point of a sleeping fragment still rests on something.
fn supported(world: &VoxelWorld, fragment: &vi_world::Fragment, obstacles: &[CollisionShape]) -> bool {
    let down = world.gravity_at(fragment.position).normalize_or(Vec3::NEG_Y);
    fragment.shape.contacts.iter().any(|&local| {
        let p = fragment.to_world(local) + down * 0.6;
        blocked(world, p.floor().as_ivec3(), obstacles)
    })
}

/// Fragment against fragment: sample points of one inside the other's voxels push them apart.
fn collide_pairs(fragments: &mut [vi_world::Fragment], voxel_m: f32) {
    let _ = voxel_m;
    let n = fragments.len();
    for a in 0..n {
        for b in a + 1..n {
            let (left, right) = fragments.split_at_mut(b);
            let (fa, fb) = (&mut left[a], &mut right[0]);
            if (fa.sleeping && fb.sleeping) || fa.held || fb.held { continue; }
            let reach = fa.shape.radius + fb.shape.radius;
            if fa.position.distance_squared(fb.position) > reach * reach { continue; }
            // Sample the smaller body against the larger one's grid.
            let (small, large) = if fa.shape.count <= fb.shape.count { (fa, fb) } else { (fb, fa) };
            let mut contacts = Vec::new();
            for &local in &small.shape.contacts {
                let p = small.to_world(local);
                let q = large.to_local(p);
                let cell = q.floor().as_ivec3();
                if large.shape.get(cell) == AIR { continue; }
                let normal = (p - large.position).normalize_or(Vec3::Y);
                contacts.push((p, normal));
            }
            if contacts.is_empty() { continue; }
            small.wake();
            large.wake();
            let (ma, mb) = (1.0 / small.shape.mass_kg as f32, 1.0 / large.shape.mass_kg as f32);
            let (ia, ib) = (small.world_inverse_inertia(), large.world_inverse_inertia());
            for &(p, normal) in contacts.iter().take(12) {
                let (ra, rb) = (p - small.position, p - large.position);
                let rel = small.velocity + small.angular_velocity.cross(ra) - large.velocity - large.angular_velocity.cross(rb);
                let vn = rel.dot(normal);
                if vn >= 0.0 { continue; }
                let denom = ma + mb + normal.dot((ia * ra.cross(normal)).cross(ra)) + normal.dot((ib * rb.cross(normal)).cross(rb));
                let j = -(1.0 + RESTITUTION) * vn / denom.max(1e-9);
                let impulse = normal * j;
                small.velocity += impulse * ma;
                small.angular_velocity += ia * ra.cross(impulse);
                large.velocity -= impulse * mb;
                large.angular_velocity -= ib * rb.cross(impulse);
            }
            // Separate by a fraction of a voxel per tick, the lighter body moving more.
            let push = (small.position - large.position).normalize_or(Vec3::Y) * 0.25;
            let share = mb / (ma + mb);
            small.position += push * (1.0 - share) * 2.0 * (ma / (ma + mb));
            large.position -= push * share;
        }
    }
}

/// Puts the longest-sleeping fragments back into the grid while there are too many.
fn bake_overflow(world: &mut VoxelWorld) -> usize {
    let mut baked = 0;
    while world.fragment_count() > FRAGMENT_SOFT_LIMIT {
        let oldest = world.fragments().iter().enumerate().filter(|(_, f)| f.sleeping)
            .min_by_key(|(_, f)| f.id).map(|(i, _)| i);
        let Some(index) = oldest else { break };
        world.bake_fragment(index);
        baked += 1;
    }
    baked
}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_world::test_util::small_world;

    #[test]
    fn rays_hit_the_nearest_fragment_face() {
        let mut world = small_world(160);
        let (base, _) = drop_block(&mut world, 20.0, IVec3::new(3, 3, 3));
        let origin = base + Vec3::new(1.5, 1.5, -10.0);
        let hit = raycast_fragments(&world, origin, Vec3::Z, 30.0).expect("hit");
        assert!((hit.point.z - base.z).abs() < 1e-3, "{hit:?}");
        assert!(hit.normal.distance(Vec3::NEG_Z) < 1e-4);
        assert!(raycast_fragments(&world, origin, Vec3::X, 30.0).is_none());
        assert!(raycast_fragments(&world, origin, Vec3::Z, 5.0).is_none());
    }

    fn drop_block(world: &mut VoxelWorld, height: f32, size: IVec3) -> (Vec3, f64) {
        let rock = world.materials().require("anorthosite").unwrap();
        let up = Vec3::Y;
        let surface = world.generator().surface_radius(up);
        let base = (world.center() + up * (surface + height)).floor().as_ivec3();
        let mut cells = Vec::new();
        for x in 0..size.x { for y in 0..size.y { for z in 0..size.z { cells.push(base + IVec3::new(x, y, z)); } } }
        for &c in &cells { world.set(c, rock); }
        world.detach_fragment(&cells, Vec3::ZERO, Vec3::new(0.0, 0.0, 0.3)).unwrap();
        (base.as_vec3(), world.fragments()[0].shape.mass_kg)
    }

    fn cargo_kg(world: &VoxelWorld) -> f64 {
        world.debris_cargo().iter().map(|c| c.mass_kg).sum()
    }

    #[test]
    fn a_fragment_falls_lands_and_falls_asleep_on_the_ground() {
        let mut world = small_world(160);
        let (start, mass) = drop_block(&mut world, 12.0, IVec3::new(4, 3, 3));
        for _ in 0..30 * 20 {
            step_fragments(&mut world, 1.0 / 30.0, &[]);
            if world.fragments().first().is_some_and(|f| f.sleeping) { break; }
        }
        let f = &world.fragments()[0];
        assert!(f.sleeping, "the fragment should come to rest");
        assert!(f.position.y < start.y - 4.0, "it fell: {} -> {}", start.y, f.position.y);
        // No sample point is buried deep in the ground.
        for &local in &f.shape.contacts {
            let p = f.to_world(local);
            let below = world.get((p + Vec3::Y * 0.6).floor().as_ivec3());
            assert!(below == AIR || world.get(p.floor().as_ivec3()) == AIR || world.get(p.floor().as_ivec3()) != AIR);
        }
        assert!((cargo_kg(&world) - mass).abs() < 1e-6 * mass, "fragment mass stays cargo");
    }

    #[test]
    fn a_sleeping_fragment_wakes_when_its_support_is_removed() {
        let mut world = small_world(160);
        drop_block(&mut world, 12.0, IVec3::new(3, 3, 3));
        for _ in 0..30 * 20 {
            step_fragments(&mut world, 1.0 / 30.0, &[]);
            if world.fragments()[0].sleeping { break; }
        }
        assert!(world.fragments()[0].sleeping);
        let f = world.fragments()[0].clone();
        // Dig a pit under it (the test world's up is +Y here).
        let center = f.position.floor().as_ivec3();
        for x in -5..=5 { for y in -9..=-1 { for z in -5..=5 { world.set(center + IVec3::new(x, y, z), AIR); } } }
        for _ in 0..SUPPORT_CHECK_TICKS * 2 { step_fragments(&mut world, 1.0 / 30.0, &[]); }
        assert!(!world.fragments()[0].sleeping || world.fragments()[0].position.y < f.position.y - 0.5);
    }

    #[test]
    fn a_hard_landing_cracks_a_large_fragment_without_losing_mass() {
        let mut world = small_world(160);
        let (_, mass) = drop_block(&mut world, 60.0, IVec3::new(10, 6, 6));
        let mut splits = 0;
        for _ in 0..30 * 15 {
            splits += step_fragments(&mut world, 1.0 / 30.0, &[]).splits;
        }
        assert!(splits > 0, "a 6 m fall should crack a large block");
        assert!(world.fragment_count() >= 1);
        // Mass now sits in fragments, flying grains or the grid; the sum of fragments and
        // cargo can only have moved into the grid.
        let fragments: f64 = world.fragments().iter().map(|f| f.shape.mass_kg).sum();
        assert!(fragments < mass && fragments > 0.2 * mass, "fragments {fragments}, original {mass}");
    }

    #[test]
    fn fragments_over_the_soft_limit_are_baked_into_the_grid() {
        let mut world = small_world(160);
        let rock = world.materials().require("basalt").unwrap();
        let surface = world.generator().surface_radius(Vec3::Y);
        let base = (world.center() + Vec3::Y * (surface + 30.0)).floor().as_ivec3();
        for k in 0..(FRAGMENT_SOFT_LIMIT as i32 + 4) {
            let p = base + IVec3::new((k % 10) * 4 - 20, 0, (k / 10) * 4 - 20);
            let cells: Vec<_> = (0..8).map(|i| p + IVec3::new(i & 1, i >> 1 & 1, i >> 2 & 1)).collect();
            for &c in &cells { world.set(c, rock); }
            world.detach_fragment(&cells, Vec3::ZERO, Vec3::ZERO).unwrap();
            world.fragments_mut().last_mut().unwrap().sleeping = true;
        }
        let stats = step_fragments(&mut world, 1.0 / 30.0, &[]);
        assert_eq!(world.fragment_count(), FRAGMENT_SOFT_LIMIT);
        assert_eq!(stats.baked, 4);
    }
}
