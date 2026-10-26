//! First-person controller on a spherical voxel world.
//!
//! The body is three spheres stacked along local up (towards space). Collision pushes each
//! sphere out of the closest point of overlapping voxel boxes, which works for any up vector,
//! unlike an axis-aligned box.

use glam::{IVec3, Vec2, Vec3};
use vi_core::AIR;
use vi_world::World;

/// Physical constants in metres/seconds; converted to voxels internally.
#[derive(Clone, Copy, Debug)]
pub struct PlayerConfig {
    /// Reference gravity for jumping, m/s²: the pull the legs are tuned for. Actual gravity
    /// comes from the world, so jumps get higher as the moon loses mass.
    pub gravity: f32,
    pub walk_speed: f32,
    pub sprint_multiplier: f32,
    pub jump_height: f32,
    /// Body height and radius, metres.
    pub height: f32,
    pub radius: f32,
    /// Eye height above feet, metres.
    pub eye_height: f32,
    /// Free-fly speed, m/s.
    pub fly_speed: f32,
    /// Tallest ledge walked up without jumping, metres.
    pub step_height: f32,
}

impl Default for PlayerConfig {
    fn default() -> Self {
        Self {
            gravity: 1.62,
            walk_speed: 4.5,
            sprint_multiplier: 2.2,
            jump_height: 1.4,
            height: 1.8,
            radius: 0.35,
            eye_height: 1.65,
            fly_speed: 12.0,
            step_height: 0.55,
        }
    }
}

/// Per-update input, already mapped from keys and mouse.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlayerInput {
    /// -1..1 along view forward / right.
    pub forward: f32,
    pub right: f32,
    /// -1..1 along local up; noclip only.
    pub up: f32,
    pub jump: bool,
    pub sprint: bool,
    /// Mouse delta, radians.
    pub look: Vec2,
}

pub struct Player {
    /// Feet position, world voxel coordinates.
    pub feet: Vec3,
    pub velocity: Vec3,
    /// Heading in the local tangent plane.
    pub heading: Vec3,
    /// Radians, positive looks up.
    pub pitch: f32,
    pub grounded: bool,
    pub noclip: bool,
    pub config: PlayerConfig,
}

/// Steering authority left on the ground when gravity has all but vanished.
const MIN_GRIP: f32 = 0.15;
/// Largest move per collision substep, voxels.
const MAX_SUBSTEP: f32 = 0.35;
/// Submillimetre separation avoids re-entering a contact through f32 rounding at world scale.
const CONTACT_SKIN: f32 = 0.01;
/// Flight altitudes, as fractions of the moon radius, over which W/S change from flying along
/// the view to orbiting the moon.
const ORBIT_BLEND: (f32, f32) = (0.08, 0.25);
/// Orbiting rate far from the moon, radians per second (×3 with sprint).
const ORBIT_RATE: f32 = 0.35;
/// Far-flight climb and descent speed per unit altitude, 1/s: zooming covers the same fraction
/// of the distance every second.
const ZOOM_RATE: f32 = 0.8;

fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Player {
    pub fn new(feet: Vec3, heading: Vec3, config: PlayerConfig) -> Self {
        Self { feet, velocity: Vec3::ZERO, heading, pitch: -0.1, grounded: false, noclip: false, config }
    }

    fn vox(&self, metres: f32) -> f32 {
        metres * vi_core::units::VOXELS_PER_METRE
    }

    /// Unit vector away from the moon centre at the player's position.
    pub fn up(&self, world: &World) -> Vec3 {
        world.up_at(self.feet)
    }

    pub fn eye(&self, world: &World) -> Vec3 {
        self.feet + self.up(world) * self.vox(self.config.eye_height)
    }

    pub fn view_dir(&self, world: &World) -> Vec3 {
        let up = self.up(world);
        (self.heading * self.pitch.cos() + up * self.pitch.sin()).normalize()
    }

    /// Re-projects the heading onto the current tangent plane (parallel transport while walking
    /// around the sphere).
    fn tangent_basis(&mut self, up: Vec3) -> (Vec3, Vec3) {
        let mut heading = self.heading - up * self.heading.dot(up);
        if heading.length_squared() < 1e-8 {
            heading = up.any_orthonormal_vector();
        }
        self.heading = heading.normalize();
        let right = self.heading.cross(up);
        (self.heading, right)
    }

    pub fn update(&mut self, world: &World, input: &PlayerInput, dt: f32) {
        let up = self.up(world);
        self.tangent_basis(up);
        // Yaw around local up (positive look.x turns towards screen right = heading × up),
        // pitch clamped short of vertical.
        let (s, c) = input.look.x.sin_cos();
        let right0 = self.heading.cross(up);
        self.heading = (self.heading * c + right0 * s).normalize();
        self.pitch = (self.pitch - input.look.y).clamp(-1.55, 1.55);
        let (heading, right) = self.tangent_basis(up);

        if self.noclip {
            self.fly(world, input, dt, heading, right, up);
            return;
        }

        let mut speed = self.vox(self.config.walk_speed);
        if input.sprint {
            speed *= self.config.sprint_multiplier;
        }
        let wish = (heading * input.forward + right * input.right).normalize_or_zero() * speed;
        let v_up = self.velocity.dot(up);
        let mut v_h = self.velocity - up * v_up;
        // Feet need weight to push against: grip, and with it steering, fades with gravity.
        let local_g = world.gravity_at(self.feet).length();
        let grip = world.body().traction(local_g).max(MIN_GRIP);
        let control = if self.grounded { 14.0 * grip } else { 2.0 };
        v_h += (wish - v_h) * (control * dt).min(1.0);
        let mut v_up = v_up - self.vox(local_g) * dt;
        if input.jump && self.grounded {
            v_up = (2.0 * self.vox(self.config.gravity) * self.vox(self.config.jump_height)).sqrt();
        }
        self.velocity = v_h + up * v_up;

        let travel = self.velocity.length() * dt;
        let steps = (travel / MAX_SUBSTEP).ceil().max(1.0) as u32;
        let sub_dt = dt / steps as f32;
        let was_grounded = self.grounded;
        let step_height = self.vox(self.config.step_height);
        self.grounded = false;
        for _ in 0..steps {
            let before = self.feet;
            self.feet += self.velocity * sub_dt;
            let blocked_sideways = self.resolve(world, up);
            if blocked_sideways && was_grounded && wish != Vec3::ZERO {
                let stepped = before + self.velocity * sub_dt + up * step_height;
                if !self.overlaps(world, stepped, up) {
                    self.feet = stepped;
                }
            }
        }
        // Resting contact: in weak gravity a frame's fall is shorter than the contact skin, so the
        // body hovers just above the ground without ever being pushed out of it.
        if !self.grounded && self.velocity.dot(up) <= 0.0 && self.overlaps(world, self.feet - up * (CONTACT_SKIN * 2.0), up) {
            self.grounded = true;
        }
    }

    /// Free flight. Near the ground W/S follow the view; far from the moon they swing the camera
    /// around it at a fixed angular rate, and Space/Ctrl zoom at a rate proportional to altitude.
    fn fly(&mut self, world: &World, input: &PlayerInput, dt: f32, heading: Vec3, right: Vec3, up: Vec3) {
        let boost = if input.sprint { 6.0 } else { 1.0 };
        let speed = self.vox(self.config.fly_speed) * boost;
        let near = (self.view_dir(world) * input.forward + right * input.right + up * input.up).normalize_or_zero() * speed;

        let offset = self.feet - world.center();
        let r = offset.length().max(1.0);
        let radial = offset / r;
        let altitude = (r - world.radius()).max(0.0);
        let orbit = smoothstep(ORBIT_BLEND.0 * world.radius(), ORBIT_BLEND.1 * world.radius(), altitude);
        self.velocity = if orbit > 0.0 {
            // Along great circles: the tangent part of heading and right, whatever the pitch.
            let tangent = |v: Vec3| (v - radial * v.dot(radial)).normalize_or_zero();
            let swing = (tangent(heading) * input.forward + tangent(right) * input.right).normalize_or_zero();
            let orbit_rate = ORBIT_RATE * if input.sprint { 3.0 } else { 1.0 };
            let zoom = speed.max(altitude * ZOOM_RATE * boost);
            let far = swing * orbit_rate * r + radial * input.up * zoom;
            near.lerp(far, orbit)
        } else {
            near
        };
        let climb = self.velocity.dot(radial) * dt;
        self.feet += self.velocity * dt;
        if orbit > 0.0 {
            // A straight step along the tangent would raise the orbit a little every frame.
            let centre = world.center();
            self.feet = centre + (self.feet - centre).normalize_or(radial) * (r + climb).max(1.0);
        }
        self.grounded = false;
    }

    fn sphere_offsets(&self) -> [f32; 3] {
        let r = self.vox(self.config.radius);
        let h = self.vox(self.config.height);
        [r, h * 0.5, h - r]
    }

    /// Pushes the body out of solid voxels. Returns `true` if a wall (not floor or ceiling)
    /// blocked the lowest sphere, which is the cue for stepping up.
    fn resolve(&mut self, world: &World, up: Vec3) -> bool {
        let r = self.vox(self.config.radius);
        let mut blocked = false;
        for _ in 0..4 {
            let mut any = false;
            for (i, offset) in self.sphere_offsets().into_iter().enumerate() {
                let mut centre = self.feet + up * offset;
                let lo = (centre - Vec3::splat(r)).floor().as_ivec3();
                let hi = (centre + Vec3::splat(r)).floor().as_ivec3();
                for z in lo.z..=hi.z {
                    for y in lo.y..=hi.y {
                        for x in lo.x..=hi.x {
                            let cell = IVec3::new(x, y, z);
                            let min = cell.as_vec3();
                            let closest = centre.clamp(min, min + Vec3::ONE);
                            let d = centre - closest;
                            let dist2 = d.length_squared();
                            if dist2 >= r * r || world.get(cell) == AIR {
                                continue;
                            }
                            let dist = dist2.sqrt();
                            let n = if dist > 1e-5 { d / dist } else { up };
                            let correction = n * (r - dist + CONTACT_SKIN);
                            self.feet += correction;
                            // Later contacts must use the corrected sphere centre. At fine
                            // voxel scales dozens of contacts otherwise push the body repeatedly.
                            centre += correction;
                            let into = self.velocity.dot(n);
                            if into < 0.0 {
                                self.velocity -= n * into;
                            }
                            let vertical = n.dot(up);
                            if vertical > 0.6 {
                                self.grounded = true;
                            } else if i == 0 && vertical.abs() < 0.5 {
                                blocked = true;
                            }
                            any = true;
                        }
                    }
                }
            }
            if !any {
                break;
            }
        }
        blocked
    }

    fn overlaps(&self, world: &World, feet: Vec3, up: Vec3) -> bool {
        let r = self.vox(self.config.radius);
        for offset in self.sphere_offsets() {
            let centre = feet + up * offset;
            let lo = (centre - Vec3::splat(r)).floor().as_ivec3();
            let hi = (centre + Vec3::splat(r)).floor().as_ivec3();
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        let cell = IVec3::new(x, y, z);
                        let min = cell.as_vec3();
                        if (centre - centre.clamp(min, min + Vec3::ONE)).length_squared() < r * r && world.get(cell) != AIR {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_world::test_util::{moon_world, small_world};

    #[test]
    fn falls_onto_surface_and_stands() {
        let world = small_world(640);
        let dir = Vec3::new(0.05, 1.0, 0.08).normalize();
        let surface = world.generator().surface_radius(dir);
        let start = world.center() + dir * (surface + 12.0);
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        for _ in 0..600 {
            player.update(&world, &PlayerInput::default(), 1.0 / 60.0);
        }
        assert!(player.grounded, "never landed");
        let r = (player.feet - world.center()).length();
        assert!((r - surface).abs() < 8.0, "feet at r={r}, surface ~{surface}");
        assert!(!player.overlaps(&world, player.feet, player.up(&world)), "stuck inside terrain");
    }

    #[test]
    fn positive_mouse_x_turns_towards_screen_right() {
        let world = small_world(640);
        let start = world.center() + Vec3::Y * 200.0;
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        player.noclip = true;
        let screen_right = Vec3::Z.cross(Vec3::Y);
        player.update(&world, &PlayerInput { look: Vec2::new(0.3, 0.0), ..Default::default() }, 0.0);
        assert!(player.heading.dot(screen_right) > 0.2, "heading {}", player.heading);
    }

    #[test]
    fn far_flight_forward_orbits_the_moon_at_constant_altitude() {
        let world = small_world(640);
        let r0 = world.radius() * 2.0;
        let start = world.center() + Vec3::Y * r0;
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        player.noclip = true;
        // Looking straight down at the moon: W must still swing around it, not dive in.
        player.pitch = -1.5;
        let forward = PlayerInput { forward: 1.0, ..Default::default() };
        for _ in 0..120 {
            player.update(&world, &forward, 1.0 / 60.0);
        }
        let offset = player.feet - world.center();
        let swept = offset.normalize().dot(Vec3::Y).acos();
        assert!((offset.length() - r0).abs() < r0 * 0.01, "altitude drifted to {}", offset.length());
        assert!((swept - ORBIT_RATE * 2.0).abs() < 0.05, "swept {swept} rad");
        assert!(offset.z > 0.0, "orbited away from the heading");
    }

    #[test]
    fn walks_without_sinking() {
        let world = small_world(640);
        let dir = Vec3::new(0.05, 1.0, 0.08).normalize();
        let start = world.center() + dir * (world.generator().surface_radius(dir) + 6.0);
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        let idle = PlayerInput::default();
        for _ in 0..300 {
            player.update(&world, &idle, 1.0 / 60.0);
        }
        let walk = PlayerInput { forward: 1.0, ..Default::default() };
        let from = player.feet;
        for _ in 0..240 {
            player.update(&world, &walk, 1.0 / 60.0);
        }
        assert!((player.feet - from).length() > 8.0, "did not move");
        assert!(!player.overlaps(&world, player.feet, player.up(&world)));
    }

    /// Highest point reached by a jump, voxels above the standing spot.
    fn jump_apex(world: &mut World) -> f32 {
        let dir = Vec3::new(0.05, 1.0, 0.08).normalize();
        let start = world.center() + dir * (world.generator().surface_radius(dir) + 6.0);
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        for _ in 0..300 {
            player.update(world, &PlayerInput::default(), 1.0 / 60.0);
        }
        assert!(player.grounded, "never landed");
        let (stand, up) = (player.feet, player.up(world));
        player.update(world, &PlayerInput { jump: true, ..Default::default() }, 1.0 / 60.0);
        let mut apex = 0.0f32;
        for _ in 0..1800 {
            player.update(world, &PlayerInput::default(), 1.0 / 60.0);
            apex = apex.max((player.feet - stand).dot(up));
        }
        apex
    }

    #[test]
    fn the_same_jump_carries_much_higher_once_the_moon_has_lost_mass() {
        let mut world = moon_world(640);
        let normal = jump_apex(&mut world);
        // 1.4 m at 5 cm per voxel is about 28 voxels.
        assert!((20.0..36.0).contains(&normal), "normal jump apex {normal} voxels");

        let mass = world.body().intact_mass_kg();
        let center = world.center();
        world.body_mut().add_mass(center, -0.9 * mass);
        world.body_mut().tick(0.0);
        let light = jump_apex(&mut world);
        assert!(light > normal * 2.5, "weak-gravity jump {light} vs {normal}");
    }
}
