//! First-person controller on a spherical voxel world.
//!
//! A single capsule slides over voxel terrain. Ground pressure is derived from its bottom
//! contact, and short terrain corrections are filtered out of the eye position.

use glam::{IVec3, Vec2, Vec3};
use vi_core::{CollisionShape, FootPressure, OrientedBox, OrientedCapsule, OrientedCylinder, AIR};
use vi_world::{VoxelWorld, BRICK_SIZE};

pub mod fracture;
pub mod fragments;

/// Physical constants in metres/seconds; converted to voxels internally.
#[derive(Clone, Copy, Debug)]
pub struct PlayerConfig {
    /// Supported mass, including the suit, kg.
    pub mass_kg: f32,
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
    /// Body and eye height while crouched, metres.
    pub crouch_height: f32,
    pub crouch_eye_height: f32,
    /// Walk speed factor while crouched; sprint is ignored.
    pub crouch_speed_multiplier: f32,
    /// Walk speed factor while a tool is in use; sprint is ignored.
    pub tool_use_speed_multiplier: f32,
    /// Eye offset ahead of the body axis, metres. Past the chest, so looking down shows only the
    /// front of the torso and the hands, never its top.
    pub eye_forward: f32,
    /// Free-fly speed, m/s.
    pub fly_speed: f32,
    /// Tallest ledge walked up without jumping, metres.
    pub step_height: f32,
}

impl Default for PlayerConfig {
    fn default() -> Self {
        Self {
            mass_kg: 100.0,
            gravity: 1.62,
            walk_speed: 2.2,
            sprint_multiplier: 1.8,
            jump_height: 1.4,
            height: 2.0,
            radius: 0.35,
            eye_height: 1.7,
            crouch_height: 1.2,
            crouch_eye_height: 1.14,
            crouch_speed_multiplier: 0.45,
            tool_use_speed_multiplier: 0.65,
            eye_forward: 0.20,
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
    /// A tool is being used (digging, drilling, vacuuming, throwing): walking is slowed by
    /// `PlayerConfig::tool_use_speed_multiplier` and sprint is ignored.
    pub using_tool: bool,
    /// Held crouch key; crouches on the ground and descends with a jetpack in the air.
    pub crouch: bool,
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
    /// Monotonic contact events, retained across physics substeps for suit audio.
    pub jump_count: u64,
    pub landing_count: u64,
    pub last_landing_speed_m_s: f32,
    pub noclip: bool,
    pub config: PlayerConfig,
    /// Radians around the walk cycle.
    pub walk_phase: f32,
    /// Animation strength, from 0 at rest to 1 while moving.
    pub walk_amount: f32,
    /// Collision body is the short one. Standing up waits for headroom.
    crouching: bool,
    /// Eased 0 (standing) .. 1 (crouched); drives the camera only.
    crouch_amount: f32,
    /// Contact load waiting for a footprint stamp at the next simulation tick.
    landing_pressure_g: f32,
    landing_speed_m_s: f32,
    foot_contact_mask: u8,
    next_foot: u8,
    footprint_distance_m: f32,
    /// Visual height compensation only; never feeds back into collision or gravity.
    eye_offset: f32,
    /// The jetpack the player has been given, if any.
    pub jetpack: Option<Jetpack>,
    /// Jetpack overload, 0 (cool) .. 1 (overloaded).
    jet_heat: f32,
    /// Overloaded: the jetpack stays off until the gauge has cooled back to zero.
    jet_locked: bool,
    /// The player has touched the ground since the last thrust: the gauge cools, in the air too.
    jet_recharging: bool,
    /// The jetpack burned this update.
    jetting: bool,
    /// Flight keys held during the previous physics step.
    flight_keys_held: u8,
    /// A jump or deliberate flight above the ground-clearance limit has been initiated
    /// since the player last touched the ground.
    jet_armed: bool,
    /// Flight keys pressed after the jump, or armed in free fall, and still held.
    jet_keys: u8,
    /// Eased 0..1 dash strength; leans the body toward `jet_dir` without moving the camera.
    jet_dash: f32,
    /// Unit direction of the dash acceleration in world space, eased while dashing.
    jet_dir: Vec3,
    building_colliders: Vec<OrientedBox>,
    wheel_colliders: Vec<OrientedCylinder>,
}

const FLIGHT_LIFT: u8 = 1 << 0;
const FLIGHT_DASH: u8 = 1 << 1;
const FLIGHT_DESCEND: u8 = 1 << 2;
/// Above this distance from the ground, Space is flight rather than a jump.
const JET_GROUND_CLEARANCE_M: f32 = 2.0;

/// Share of the way the body's up axis leans toward the dash acceleration at full dash
/// (0.5 leans a horizontal dash by 45°).
const JET_DASH_LEAN: f32 = 0.5;
/// Forward dash acceleration and top speed relative to the jetpack's lift and rise rate.
const JET_DASH_ACCEL_SCALE: f32 = 2.0;
const JET_DASH_SPEED_SCALE: f32 = 2.0;
/// Rate at which the view eases into and out of the dash tilt, 1/s.
const JET_DASH_EASE: f32 = 8.0;

/// Seconds the overload gauge takes to fall from full to zero.
pub const JET_COOL_S: f32 = 15.0;

/// A jetpack of one level; a player without one has `None`.
#[derive(Clone, Copy, Debug)]
pub struct Jetpack {
    /// Seconds of continuous thrust that fill the overload gauge.
    pub fill_s: f32,
    /// Upward acceleration the thrust adds on top of cancelling the local pull, m/s².
    pub lift_m_s2: f32,
    /// The thrust stops adding speed beyond this rise rate, m/s.
    pub max_rise_m_s: f32,
}

/// Steering authority left on the ground when gravity has all but vanished.
const MIN_GRIP: f32 = 0.15;
/// Rate at which ground velocity approaches the wish velocity, 1/s at full grip.
const GROUND_RESPONSE: f32 = 36.0;
/// Same, with no movement keys held.
const GROUND_BRAKE: f32 = 60.0;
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
        Self {
            feet,
            velocity: Vec3::ZERO,
            heading,
            pitch: -0.1,
            grounded: false,
            jump_count: 0,
            landing_count: 0,
            last_landing_speed_m_s: 0.0,
            noclip: false,
            config,
            walk_phase: 0.0,
            walk_amount: 0.0,
            crouching: false,
            crouch_amount: 0.0,
            landing_pressure_g: 0.0,
            landing_speed_m_s: 0.0,
            foot_contact_mask: 0,
            next_foot: 0,
            footprint_distance_m: 0.0,
            eye_offset: 0.0,
            jetpack: None,
            jet_heat: 0.0,
            jet_locked: false,
            jet_recharging: false,
            jetting: false,
            flight_keys_held: 0,
            jet_armed: false,
            jet_keys: 0,
            jet_dash: 0.0,
            jet_dir: Vec3::ZERO,
            building_colliders: Vec::new(),
            wheel_colliders: Vec::new(),
        }
    }

    /// Replace the nearby oriented building colliders used by movement and headroom checks.
    pub fn set_building_colliders(&mut self, colliders: Vec<OrientedBox>) {
        self.building_colliders = colliders;
    }

    /// Replace the current solid cores of articulated excavator wheels.
    pub fn set_wheel_colliders(&mut self, colliders: Vec<OrientedCylinder>) {
        self.wheel_colliders = colliders;
    }

    /// External impulse expressed as a velocity change in metres per second.
    pub fn apply_impulse_m_s(&mut self, delta: Vec3) {
        if self.noclip || !delta.is_finite() || delta.length_squared() < 1e-10 { return; }
        self.velocity += delta * vi_core::units::VOXELS_PER_METRE;
        self.grounded = false;
        self.landing_pressure_g = 0.0;
        self.landing_speed_m_s = 0.0;
        self.foot_contact_mask = 0;
    }

    /// Jetpack overload gauge, 0..1.
    pub fn jet_heat(&self) -> f32 {
        self.jet_heat
    }

    /// Restores the overload gauge (0..1) and lock, e.g. from a save file.
    pub fn restore_jet(&mut self, heat: f32, locked: bool) {
        self.jet_heat = heat.clamp(0.0, 1.0);
        self.jet_locked = locked;
    }

    /// The gauge hit 100% and the jetpack is off until it has cooled to zero.
    pub fn jet_locked(&self) -> bool {
        self.jet_locked
    }

    /// The jetpack is burning.
    pub fn jetting(&self) -> bool {
        self.jetting
    }

    /// The jetpack dashes (Shift with a movement key); eases out after release.
    pub fn jet_dashing(&self) -> bool {
        self.jet_dash > 0.3
    }

    /// Up axis of the visible body: leans toward the dash acceleration while jet-dashing.
    /// The camera is unaffected.
    pub fn body_up(&self, world: &VoxelWorld) -> Vec3 {
        let up = self.up(world);
        if self.jet_dash <= 0.0 || self.jet_dir == Vec3::ZERO {
            return up;
        }
        (up + (self.jet_dir - up) * (self.jet_dash * JET_DASH_LEAN)).normalize_or(up)
    }

    fn vox(&self, metres: f32) -> f32 {
        metres * vi_core::units::VOXELS_PER_METRE
    }

    /// Unit vector away from the moon centre at the player's position.
    pub fn up(&self, world: &VoxelWorld) -> Vec3 {
        world.up_at(self.feet)
    }

    /// Collision-free room for a standing player, independent of support.
    /// Callers must also check world bounds and materialize the destination.
    pub fn can_fit_at(&self, world: &VoxelWorld, feet: Vec3) -> bool {
        feet.is_finite() && !self.overlaps_height(world, feet, world.up_at(feet), self.config.height)
    }

    /// Reset local motion/contact/view interpolation at a validated discontinuity.
    /// Preserve equipment and monotonic audio event counters; no world edit.
    pub fn relocate(&mut self, world: &VoxelWorld, feet: Vec3, grounded: bool) {
        let up = world.up_at(feet);
        let heading = (self.heading - up * self.heading.dot(up)).normalize_or(up.any_orthonormal_vector());
        self.feet = feet;
        self.heading = heading;
        self.velocity = Vec3::ZERO;
        self.grounded = grounded;
        self.last_landing_speed_m_s = 0.0;
        self.walk_phase = 0.0;
        self.walk_amount = 0.0;
        self.crouching = false;
        self.crouch_amount = 0.0;
        self.landing_pressure_g = 0.0;
        self.landing_speed_m_s = 0.0;
        self.foot_contact_mask = 0;
        self.next_foot = 0;
        self.footprint_distance_m = 0.0;
        self.eye_offset = 0.0;
        self.jetting = false;
        self.flight_keys_held = 0;
        self.jet_armed = false;
        self.jet_keys = 0;
        self.jet_dash = 0.0;
        self.jet_dir = Vec3::ZERO;
    }

    /// Whether a standing player fits at this position and has ground beneath them.
    pub fn can_stand_at(&self, world: &VoxelWorld, feet: Vec3) -> bool {
        let up = world.up_at(feet);
        !self.overlaps_height(world, feet, up, self.config.height)
            && self.overlaps_height(world, feet - up * self.vox(0.35), up, self.config.height)
    }

    pub fn eye(&self, world: &VoxelWorld) -> Vec3 {
        let forward = self.heading.normalize_or_zero();
        let eye_height = self.config.eye_height + (self.config.crouch_eye_height - self.config.eye_height) * self.crouch_amount;
        self.feet + self.up(world) * (self.vox(eye_height) + self.eye_offset) + forward * self.vox(self.config.eye_forward)
    }

    pub fn is_crouching(&self) -> bool {
        self.crouching
    }

    /// Vertical scale of the visible body: 1 standing, down to the eye-height ratio crouched.
    pub fn crouch_scale(&self) -> f32 {
        1.0 + (self.config.crouch_eye_height / self.config.eye_height - 1.0) * self.crouch_amount
    }

    fn body_height_m(&self) -> f32 {
        if self.crouching { self.config.crouch_height } else { self.config.height }
    }

    pub fn view_dir(&self, world: &VoxelWorld) -> Vec3 {
        let up = self.up(world);
        let pitch = self.pitch.max(-1.55);
        (self.heading * pitch.cos() + up * pitch.sin()).normalize()
    }

    /// The only physical player collider; animation and footprint samples are not solids.
    pub fn collider(&self, world: &VoxelWorld) -> OrientedCapsule {
        self.collider_at(self.feet, self.up(world))
    }

    fn collider_at(&self, feet: Vec3, up: Vec3) -> OrientedCapsule {
        self.collider_with_height(feet, up, self.body_height_m())
    }

    fn collider_with_height(&self, feet: Vec3, up: Vec3, height_m: f32) -> OrientedCapsule {
        let radius = self.vox(self.config.radius);
        let height = self.vox(height_m).max(radius * 2.0);
        OrientedCapsule {
            center: feet + up * (height * 0.5),
            axis: up,
            radius,
            half_segment: height * 0.5 - radius,
        }
    }

    /// Consumes the strongest landing or walking contact since the last simulation tick.
    pub fn take_landing_pressure_g(&mut self) -> f32 {
        self.take_foot_pressure().load_factor
    }

    pub fn pending_foot_pressure(&self) -> FootPressure {
        FootPressure { mass_kg: self.config.mass_kg, load_factor: self.landing_pressure_g, impact_speed_m_s: self.landing_speed_m_s, feet: self.foot_contact_mask }
    }

    pub fn take_foot_pressure(&mut self) -> FootPressure {
        let pressure = self.pending_foot_pressure();
        if pressure.feet.count_ones() == 1 {
            self.next_foot ^= 1;
        }
        self.foot_contact_mask = 0;
        self.landing_pressure_g = 0.0;
        self.landing_speed_m_s = 0.0;
        pressure
    }

    /// Reads the strongest landing load without consuming it.
    pub fn pending_landing_pressure_g(&self) -> f32 {
        self.landing_pressure_g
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

    /// Support distance along local gravity, measured from the feet, not the
    /// camera or the moon radius. The terrain DDA tests only this short ray;
    /// the same segment tests the model colliders that have no terrain voxels.
    fn ground_within_jet_clearance(&self, world: &VoxelWorld, up: Vec3) -> bool {
        let distance = self.vox(JET_GROUND_CLEARANCE_M);
        if vi_world::raycast(world, self.feet, -up, distance).is_some() {
            return true;
        }
        // A ray-sized capsule reuses the exact segment / box and finite
        // cylinder tests with only the tiny contact skin for boundary ties.
        let probe = OrientedCapsule {
            center: self.feet - up * (distance * 0.5),
            axis: up,
            radius: CONTACT_SKIN,
            half_segment: distance * 0.5,
        };
        self.building_colliders.iter().any(|building| probe.separation_from_box(building).is_some())
            || self.wheel_colliders.iter().any(|wheel| probe.separation_from_cylinder(wheel).is_some())
    }

    pub fn update(&mut self, world: &VoxelWorld, input: &PlayerInput, dt: f32) {
        let up = self.up(world);
        let frame_start = self.feet;
        self.tangent_basis(up);
        // Yaw around local up (positive look.x turns towards screen right = heading × up),
        // pitch clamped short of vertical.
        let (s, c) = input.look.x.sin_cos();
        let right0 = self.heading.cross(up);
        self.heading = (self.heading * c + right0 * s).normalize();
        self.pitch = (self.pitch - input.look.y).clamp(-1.55, 1.55);
        let (heading, right) = self.tangent_basis(up);
        if dt <= 0.0 {
            return;
        }

        let flight_keys = (u8::from(input.jump) * FLIGHT_LIFT)
            | (u8::from(input.sprint) * FLIGHT_DASH)
            | (u8::from(input.crouch) * FLIGHT_DESCEND);
        let new_flight_keys = flight_keys & !self.flight_keys_held;
        self.flight_keys_held = flight_keys;

        if self.noclip {
            self.fly(world, input, dt, heading, right, up);
            self.confine(world);
            self.eye_offset = 0.0;
            self.crouching = false;
            self.crouch_amount = 0.0;
            self.landing_pressure_g = 0.0;
            self.landing_speed_m_s = 0.0;
            self.foot_contact_mask = 0;
            self.footprint_distance_m = 0.0;
            self.jetting = false;
            self.jet_armed = false;
            self.jet_keys = 0;
            self.jet_dash = 0.0;
            self.jet_dir = Vec3::ZERO;
            return;
        }

        let jet = self.jetpack;
        let moving_keys = input.forward != 0.0 || input.right != 0.0;
        let flight_requested = flight_keys & (FLIGHT_LIFT | FLIGHT_DESCEND) != 0
            || (moving_keys && flight_keys & FLIGHT_DASH != 0);
        // Walking off a ledge must not require a fictitious jump. Only query
        // clearance for an otherwise unarmed flight request. Arm held keys
        // here, including a sprint key held before the edge; the press that
        // caused a real jump is still excluded by the existing jump latch.
        if jet.is_some() && !self.jet_armed && !self.grounded && flight_requested
            && !self.ground_within_jet_clearance(world, up)
        {
            self.jet_armed = true;
            self.jet_keys = flight_keys;
        }
        let jump_requested = if jet.is_some() {
            !self.jet_armed && new_flight_keys & FLIGHT_LIFT != 0
        } else {
            self.grounded && input.jump
        };
        // Takeoff or armed flight with a jetpack tries to stand even if Ctrl
        // is held. Actual standing still requires collision-free headroom.
        let crouch_held = input.crouch
            && !(jet.is_some() && (jump_requested || (self.jet_armed && !self.grounded)));
        if crouch_held && (self.grounded || self.crouching) {
            self.crouching = true;
        } else if self.crouching
            && !self.overlaps_height(world, self.feet, up, self.config.height)
        {
            self.crouching = false;
        }
        let crouch_target = if self.crouching { 1.0 } else { 0.0 };
        self.crouch_amount += (crouch_target - self.crouch_amount) * (dt * 14.0).min(1.0);

        let mut speed = self.vox(self.config.walk_speed);
        if self.crouching {
            speed *= self.config.crouch_speed_multiplier;
        } else if input.using_tool {
            speed *= self.config.tool_use_speed_multiplier;
        } else if input.sprint {
            speed *= self.config.sprint_multiplier;
        }
        let wish = (heading * input.forward + right * input.right).normalize_or_zero() * speed;
        let v_up = self.velocity.dot(up);
        let mut v_h = self.velocity - up * v_up;
        // Feet need weight to push against: grip, and with it steering, fades with gravity.
        let local_g = world.gravity_at(self.feet).length();
        let grip = world.body().traction(local_g).max(MIN_GRIP);
        // Ground response is high so movement follows the keys; braking is stronger still, so the
        // body stops within a few centimetres of releasing them. Airborne it keeps its momentum.
        let control = if !self.grounded {
            2.0
        } else if wish == Vec3::ZERO {
            GROUND_BRAKE * grip
        } else {
            GROUND_RESPONSE * grip
        };
        v_h += (wish - v_h) * (control * dt).min(1.0);
        let mut v_up = v_up - self.vox(local_g) * dt;
        let jumping = jump_requested && !self.crouching;
        if self.jet_armed && !self.grounded {
            self.jet_keys = (self.jet_keys & flight_keys) | new_flight_keys;
        } else {
            self.jet_keys = 0;
        }
        let can_burn = jet.is_some() && !self.grounded && !self.jet_locked && !self.crouching;
        let lifting = can_burn && self.jet_keys & FLIGHT_LIFT != 0;
        // Shift dashes only together with a movement key; alone it does nothing in the air.
        let dashing = can_burn && moving_keys && self.jet_keys & FLIGHT_DASH != 0;
        let descending = can_burn && self.jet_keys & FLIGHT_DESCEND != 0;
        self.jetting = lifting || dashing || descending;
        let dash_target = if dashing { 1.0 } else { 0.0 };
        self.jet_dash += (dash_target - self.jet_dash) * (dt * JET_DASH_EASE).min(1.0);
        // Shift thrusts where the movement keys point (forward follows the view pitch);
        // Shift+Space adds the vertical axis to it.
        let look = heading * self.pitch.cos() + up * self.pitch.sin();
        let keys_dir = look * input.forward + right * input.right;
        let thrust_dir = if lifting { keys_dir + up } else { keys_dir }.normalize_or(heading);
        if dashing {
            let eased = if self.jet_dir == Vec3::ZERO { thrust_dir } else { self.jet_dir + (thrust_dir - self.jet_dir) * (dt * JET_DASH_EASE).min(1.0) };
            self.jet_dir = eased.normalize_or(thrust_dir);
        }
        if self.grounded && !jumping {
            self.jet_recharging = true;
        }
        if let (true, Some(jet)) = (self.jetting, jet) {
            // New thrust interrupts the recharge until the ground is touched again.
            self.jet_recharging = false;
            self.jet_heat = (self.jet_heat + dt / jet.fill_s.max(0.1)).min(1.0);
            if self.jet_heat >= 1.0 {
                self.jet_locked = true;
            }
            if descending {
                let limit = -self.vox(jet.max_rise_m_s);
                if v_up > limit {
                    v_up = (v_up - self.vox(jet.lift_m_s2) * dt).max(limit);
                }
            } else if dashing {
                // The dash holds altitude: the thrust only cancels the local pull; the
                // view-aligned thrust below does the rest.
                v_up += self.vox(local_g) * dt;
            } else if lifting {
                if v_up < self.vox(jet.max_rise_m_s) {
                    v_up = (v_up + self.vox(local_g + jet.lift_m_s2) * dt).min(self.vox(jet.max_rise_m_s).max(v_up));
                }
            }
            if dashing {
                let top = self.vox(jet.max_rise_m_s * JET_DASH_SPEED_SCALE);
                let speed_along = (v_h + up * v_up).dot(thrust_dir);
                if speed_along < top {
                    let push = thrust_dir * (self.vox(jet.lift_m_s2 * JET_DASH_ACCEL_SCALE) * dt).min(top - speed_along);
                    v_up += push.dot(up);
                    v_h += push - up * push.dot(up);
                }
            }
        } else if self.jet_recharging {
            self.jet_heat = (self.jet_heat - dt / JET_COOL_S).max(0.0);
            if self.jet_heat == 0.0 {
                self.jet_locked = false;
            }
        }
        if jumping {
            let takeoff_speed = (2.0 * self.vox(self.config.gravity) * self.vox(self.config.jump_height)).sqrt();
            v_up = if self.grounded { takeoff_speed } else { v_up.max(takeoff_speed) };
            self.jet_armed = true;
            self.jump_count += 1;
        }
        self.velocity = v_h + up * v_up;

        let incoming_fall_speed = (-self.velocity.dot(up)).max(0.0) / vi_core::units::VOXELS_PER_METRE;
        let travel = self.velocity.length() * dt;
        let steps = (travel / MAX_SUBSTEP).ceil().max(1.0) as u32;
        let sub_dt = dt / steps as f32;
        let was_grounded = self.grounded;
        let mut landing_pending = !was_grounded;
        self.grounded = false;
        for _ in 0..steps {
            let grounded_before_step = self.grounded;
            let incoming_velocity = self.velocity;
            let before = self.feet;
            self.feet += self.velocity * sub_dt;
            let blocked_sideways = self.resolve(world, up);
            if landing_pending && !grounded_before_step && self.grounded {
                let impact_speed_m_s =
                    (-incoming_velocity.dot(up)).max(0.0) / vi_core::units::VOXELS_PER_METRE;
                self.landing_speed_m_s = self.landing_speed_m_s.max(impact_speed_m_s);
                landing_pending = false;
            }
            if blocked_sideways && was_grounded && !jumping && wish != Vec3::ZERO {
                let target = before + incoming_velocity * sub_dt;
                if let Some(stepped) = self.try_step(world, target, up) {
                    self.feet = stepped;
                    self.velocity = incoming_velocity - up * incoming_velocity.dot(up).min(0.0);
                    self.grounded = true;
                }
            }
        }
        // Resting contact: in weak gravity a frame's fall is shorter than the contact skin, so the
        // body hovers just above the ground without ever being pushed out of it.
        if !self.grounded
            && self.velocity.dot(up) <= 0.0
            && self.overlaps(world, self.feet - up * (CONTACT_SKIN * 2.0), up)
        {
            self.grounded = true;
        }
        // Follow tiny descending ledges while walking, but never glue a jump to the ground.
        if was_grounded && !self.grounded && !jumping {
            let reach = self.vox(0.10);
            if self.overlaps(world, self.feet - up * reach, up) {
                let mut lo = 0.0;
                let mut hi = reach;
                for _ in 0..8 {
                    let mid = (lo + hi) * 0.5;
                    if self.overlaps(world, self.feet - up * mid, up) { hi = mid; } else { lo = mid; }
                }
                self.feet -= up * (lo - CONTACT_SKIN).max(0.0);
                self.velocity -= up * self.velocity.dot(up);
                self.grounded = true;
            }
        }
        // Static friction: on voxel edges the contact normal turns each tick's fall into a slow
        // creep, which shakes the camera of a standing player. A displacement no larger than a
        // few ticks of free fall is not a deliberate move, so the feet stay put while idle.
        if self.grounded && was_grounded && wish == Vec3::ZERO && !jumping {
            let creep = (self.feet - frame_start).length();
            let rest_limit = 4.0 * self.vox(local_g) * dt * dt;
            if creep <= rest_limit
                && !self.overlaps(world, frame_start, up)
                && self.overlaps(world, frame_start - up * (CONTACT_SKIN * 2.0), up)
            {
                self.feet = frame_start;
                self.velocity = Vec3::ZERO;
            }
        }
        if self.grounded {
            self.jet_armed = false;
            self.jet_keys = 0;
            // Edge normals may redirect horizontal speed upward; that is a step, not a jump.
            if !jumping {
                self.velocity -= up * self.velocity.dot(up);
            }
            let delta = self.feet - frame_start;
            if !was_grounded {
                if incoming_fall_speed > 0.3 && dt > 0.0 {
                    self.landing_count += 1;
                    self.last_landing_speed_m_s = incoming_fall_speed;
                }
                self.landing_speed_m_s = self.landing_speed_m_s.max(incoming_fall_speed);
                self.landing_pressure_g = self.landing_pressure_g.max(1.0);
                self.foot_contact_mask = 3;
                self.footprint_distance_m = 0.0;
            } else if !jumping {
                let rise = delta.dot(up);
                self.eye_offset = (self.eye_offset - rise).clamp(-self.vox(0.20), self.vox(0.20));
                self.footprint_distance_m += (delta - up * rise).length() / vi_core::units::VOXELS_PER_METRE;
                if self.footprint_distance_m >= 0.45 {
                    self.landing_pressure_g = self.landing_pressure_g.max(1.0);
                    if self.foot_contact_mask == 0 {
                        self.foot_contact_mask = 1 << self.next_foot;
                    }
                    self.footprint_distance_m %= 0.45;
                }
            }
        }
        self.confine(world);
        self.eye_offset *= (-dt / 0.10).exp();
        let horizontal_velocity = self.velocity - up * self.velocity.dot(up);
        let horizontal_speed_m_s = horizontal_velocity.length() / vi_core::units::VOXELS_PER_METRE;
        self.walk_amount = (horizontal_speed_m_s / self.config.walk_speed.max(0.1)).clamp(0.0, 1.0);
        if dt > 0.0 {
            self.walk_phase =
                (self.walk_phase + horizontal_speed_m_s * dt * 2.8) % std::f32::consts::TAU;
        }
    }

    /// Keeps the player inside the moon's gravity well: at the boundary radius the position is
    /// pulled back onto the sphere and the outward part of the velocity is dropped.
    /// The boundary follows the current mass; an empty moon has no confinement.
    fn confine(&mut self, world: &VoxelWorld) {
        let centre = world.center();
        let offset = self.feet - centre;
        let r = offset.length();
        let limit = world.boundary_radius();
        if r <= limit {
            return;
        }
        let radial = offset / r;
        self.feet = centre + radial * limit;
        self.velocity -= radial * self.velocity.dot(radial).max(0.0);
    }

    /// Free flight. Near the ground W/S follow the view; far from the moon they swing the camera
    /// around it at a fixed angular rate, and Space/Ctrl zoom at a rate proportional to altitude.
    fn fly(&mut self, world: &VoxelWorld, input: &PlayerInput, dt: f32, heading: Vec3, right: Vec3, up: Vec3) {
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
        self.walk_amount = 0.0;
    }

    /// Find the lowest clear step instead of teleporting by the full allowed step height.
    fn try_step(&self, world: &VoxelWorld, target: Vec3, up: Vec3) -> Option<Vec3> {
        let limit = self.vox(self.config.step_height);
        let mut lo = 0.0;
        let mut hi = 0.5_f32.min(limit);
        while hi <= limit {
            if !self.overlaps(world, target + up * hi, up) {
                for _ in 0..6 {
                    let mid = (lo + hi) * 0.5;
                    if self.overlaps(world, target + up * mid, up) { lo = mid; } else { hi = mid; }
                }
                return Some(target + up * (hi + CONTACT_SKIN));
            }
            if hi == limit { break; }
            lo = hi;
            hi = (hi + 0.5).min(limit);
        }
        None
    }

    /// Pushes the capsule out of solid voxels.
    fn resolve(&mut self, world: &VoxelWorld, up: Vec3) -> bool {
        let mut blocked = false;
        for _ in 0..8 {
            let colliders = [CollisionShape::Capsule(self.collider_at(self.feet, up))];
            let mut correction_found = None;
            'shapes: for collider in colliders {
                let bounds = collider.aabb_half();
                let center = collider.center();
                let lo = (center - bounds).floor().as_ivec3();
                let hi = (center + bounds).floor().as_ivec3();
                let brick_lo = lo.div_euclid(IVec3::splat(BRICK_SIZE));
                let brick_hi = hi.div_euclid(IVec3::splat(BRICK_SIZE));
                for bz in brick_lo.z..=brick_hi.z {
                    for by in brick_lo.y..=brick_hi.y {
                        for bx in brick_lo.x..=brick_hi.x {
                            let brick_min = IVec3::new(bx, by, bz) * BRICK_SIZE;
                            if world.brick_is_air(brick_min) {
                                continue;
                            }
                            let cell_lo = lo.max(brick_min);
                            let cell_hi = hi.min(brick_min + IVec3::splat(BRICK_SIZE - 1));
                            for z in cell_lo.z..=cell_hi.z {
                                for y in cell_lo.y..=cell_hi.y {
                                    for x in cell_lo.x..=cell_hi.x {
                                        let cell = IVec3::new(x, y, z);
                                        if world.get(cell) == AIR {
                                            continue;
                                        }
                                        if let Some(correction) =
                                            collider.separation_from_block(cell, 1)
                                        {
                                            correction_found = Some(correction);
                                            break 'shapes;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if correction_found.is_none() {
                let capsule = self.collider_at(self.feet, up);
                correction_found = self.building_colliders.iter()
                    .find_map(|building| capsule.separation_from_box(building))
                    .or_else(|| self.wheel_colliders.iter().find_map(|wheel| capsule.separation_from_cylinder(wheel)));
            }
            let Some(correction) = correction_found else {
                break;
            };
            let normal = correction.normalize_or(up);
            self.feet += correction + normal * CONTACT_SKIN;
            let into = self.velocity.dot(normal);
            if into < 0.0 {
                self.velocity -= normal * into;
            }
            let vertical = normal.dot(up);
            if vertical > 0.6 {
                self.grounded = true;
            } else if vertical.abs() < 0.5 {
                blocked = true;
            }
        }
        blocked
    }

    fn overlaps(&self, world: &VoxelWorld, feet: Vec3, up: Vec3) -> bool {
        self.overlaps_height(world, feet, up, self.body_height_m())
    }

    fn overlaps_height(&self, world: &VoxelWorld, feet: Vec3, up: Vec3, height_m: f32) -> bool {
        let capsule = self.collider_with_height(feet, up, height_m);
        if self.building_colliders.iter().any(|building| capsule.separation_from_box(building).is_some())
            || self.wheel_colliders.iter().any(|wheel| capsule.separation_from_cylinder(wheel).is_some()) {
            return true;
        }
        for collider in [CollisionShape::Capsule(self.collider_with_height(feet, up, height_m))] {
            let bounds = collider.aabb_half();
            let center = collider.center();
            let lo = (center - bounds).floor().as_ivec3();
            let hi = (center + bounds).floor().as_ivec3();
            let brick_lo = lo.div_euclid(IVec3::splat(BRICK_SIZE));
            let brick_hi = hi.div_euclid(IVec3::splat(BRICK_SIZE));
            for bz in brick_lo.z..=brick_hi.z {
                for by in brick_lo.y..=brick_hi.y {
                    for bx in brick_lo.x..=brick_hi.x {
                        let brick_min = IVec3::new(bx, by, bz) * BRICK_SIZE;
                        if world.brick_is_air(brick_min) {
                            continue;
                        }
                        let cell_lo = lo.max(brick_min);
                        let cell_hi = hi.min(brick_min + IVec3::splat(BRICK_SIZE - 1));
                        for z in cell_lo.z..=cell_hi.z {
                            for y in cell_lo.y..=cell_hi.y {
                                for x in cell_lo.x..=cell_hi.x {
                                    let cell = IVec3::new(x, y, z);
                                    if world.get(cell) != AIR
                                        && collider.separation_from_block(cell, 1).is_some()
                                    {
                                        return true;
                                    }
                                }
                            }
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
    use glam::Quat;
    use vi_world::test_util::{moon_world, small_world};

    #[test]
    fn relocation_resets_motion_and_preserves_equipment_and_audio_counters() {
        let world = small_world(32);
        let mut player = Player::new(world.center() + Vec3::Y * 100.0, Vec3::Z, PlayerConfig::default());
        player.velocity = Vec3::new(1.0, -50.0, 3.0);
        player.grounded = true;
        player.crouching = true;
        player.crouch_amount = 1.0;
        player.landing_pressure_g = 40.0;
        player.jetting = true;
        player.jump_count = 3;
        player.landing_count = 4;
        player.jet_heat = 0.5;
        player.noclip = true;
        let feet = world.center() + Vec3::X * 100.0;
        player.relocate(&world, feet, false);
        assert_eq!(player.feet, feet);
        assert_eq!(player.velocity, Vec3::ZERO);
        assert!(!player.grounded && !player.is_crouching() && !player.jetting);
        assert_eq!(player.landing_pressure_g, 0.0);
        assert!(player.heading.dot(player.up(&world)).abs() < 1e-5);
        assert_eq!(player.jump_count, 3);
        assert_eq!(player.landing_count, 4);
        assert_eq!(player.jet_heat, 0.5);
        assert!(player.noclip);
    }

    #[test]
    fn building_box_blocks_and_supports_player_without_voxels() {
        let world = small_world(32);
        let feet = world.center() + Vec3::Y * 100.0;
        let mut player = Player::new(feet, Vec3::Z, PlayerConfig::default());
        let building = OrientedBox {
            center: feet - Vec3::Y,
            axes: [Vec3::X, Vec3::Y, Vec3::Z],
            half: Vec3::new(10.0, 1.0, 10.0),
        };
        player.set_building_colliders(vec![building]);
        assert!(!player.overlaps(&world, feet + Vec3::Y * 0.1, Vec3::Y));
        assert!(player.overlaps(&world, feet - Vec3::Y * 0.2, Vec3::Y));
        player.feet = feet - Vec3::Y * 0.2;
        player.resolve(&world, Vec3::Y);
        assert!(player.grounded);
        assert!(!player.overlaps(&world, player.feet, Vec3::Y));
    }

    #[test]
    fn wheel_core_supports_player_and_resolves_side_contact_without_blocking_its_box_corner() {
        let world = small_world(32);
        let feet = world.center() + Vec3::Y * 100.0;
        let mut player = Player::new(feet, Vec3::Z, PlayerConfig::default());
        let wheel = OrientedCylinder { center: feet - Vec3::Y * 10.0, axis: Vec3::X, radius: 10.0, half_height: 4.0 };
        player.set_wheel_colliders(vec![wheel]);
        assert!(!player.overlaps(&world, feet + Vec3::Y * 0.1, Vec3::Y));
        assert!(player.overlaps(&world, feet - Vec3::Y * 0.2, Vec3::Y));
        player.feet = feet - Vec3::Y * 0.2;
        player.resolve(&world, Vec3::Y);
        assert!(player.grounded);
        assert!(!player.overlaps(&world, player.feet, Vec3::Y));
        let side = wheel.center + Vec3::X * 5.0 - Vec3::Y * 10.0;
        player.feet = side;
        player.velocity = Vec3::NEG_X;
        assert!(player.overlaps(&world, side, Vec3::Y));
        assert!(player.resolve(&world, Vec3::Y));
        assert!(player.feet.x > side.x);
        assert!(player.velocity.x.abs() < 1e-5);
        assert!(!player.overlaps(&world, player.feet, Vec3::Y));
        let gap = wheel.center + Vec3::new(0.0, 8.0, 11.0);
        assert!(!player.overlaps(&world, gap, Vec3::Y));
        // A wheel that has moved away cannot retain a stale collision.
        player.set_wheel_colliders(vec![OrientedCylinder { center: wheel.center + Vec3::Z * 80., ..wheel }]);
        assert!(!player.overlaps(&world, side, Vec3::Y));
    }

    fn stair_world() -> (VoxelWorld, Vec3) {
        let mut world = small_world(640);
        let rock = world.materials().require("anorthosite").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 12.0)).floor().as_ivec3();
        for z in -24..=110 {
            let rise = z.max(0) / 6;
            for x in -14..=14 {
                for y in -1..=rise { world.set(base + IVec3::new(x, y, z), rock); }
            }
        }
        (world, base.as_vec3() + Vec3::new(0.5, 3.0, -12.0))
    }

    /// Horizontal velocity direction after holding one movement key for a few ticks.
    fn walk_direction(yaw_deg: f32, forward: f32, right: f32) -> (Vec3, f32) {
        let (world, start) = stair_world();
        let up = Vec3::Y;
        let heading = Quat::from_axis_angle(up, yaw_deg.to_radians()) * Vec3::Z;
        let mut player = Player::new(start, heading, PlayerConfig::default());
        for _ in 0..30 {
            player.update(&world, &PlayerInput::default(), 1.0 / 60.0);
        }
        let input = PlayerInput { forward, right, ..Default::default() };
        for _ in 0..8 {
            player.update(&world, &input, 1.0 / 60.0);
        }
        let up = player.up(&world);
        let flat = player.velocity - up * player.velocity.dot(up);
        (flat.normalize_or_zero(), flat.length())
    }

    #[test]
    fn wasd_moves_relative_to_the_view_with_equal_speed() {
        // Screen right is heading x up: for yaw 0 (facing +Z) that is -X.
        let cases = [(1.0, 0.0, Vec3::Z), (-1.0, 0.0, -Vec3::Z), (0.0, 1.0, -Vec3::X), (0.0, -1.0, Vec3::X)];
        let mut straight_speed = None;
        for yaw in [0.0f32, 90.0, 180.0] {
            let turn = Quat::from_axis_angle(Vec3::Y, yaw.to_radians());
            for (forward, right, expected) in cases {
                let (dir, speed) = walk_direction(yaw, forward, right);
                let want = turn * expected;
                assert!(dir.dot(want) > 0.98, "yaw {yaw} f{forward} r{right}: moved {dir:?}, wanted {want:?}");
                let reference = *straight_speed.get_or_insert(speed);
                assert!((speed - reference).abs() < 0.02 * reference, "speed {speed} differs from {reference}");
            }
        }
        // Diagonals are normalised: same speed as a straight key, 45 degrees between the axes.
        let (dir, speed) = walk_direction(0.0, 1.0, 1.0);
        assert!(dir.dot((Vec3::Z - Vec3::X).normalize()) > 0.98, "diagonal went {dir:?}");
        assert!((speed - straight_speed.unwrap()).abs() < 0.02 * speed, "diagonal speed {speed}");
    }

    #[test]
    fn blast_impulse_detaches_player_and_is_ignored_by_noclip() {
        let (world, start) = stair_world();
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        player.grounded = true;
        player.apply_impulse_m_s(Vec3::Y * 5.0);
        assert!(!player.grounded);
        assert_eq!(player.velocity, Vec3::Y * 50.0);
        player.update(&world, &PlayerInput::default(), 1.0 / 60.0);
        assert!(player.feet.y > start.y);
        player.noclip = true;
        let before = player.velocity;
        player.apply_impulse_m_s(Vec3::Y * 5.0);
        assert_eq!(player.velocity, before);
    }

    #[test]
    fn standing_player_is_two_metres_tall_and_cannot_stand_under_a_low_ceiling() {
        let mut world = small_world(640);
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 20.0)).floor();
        let feet = base + Vec3::new(0.5, 0.0, 0.5);
        let player = Player::new(feet, Vec3::Z, PlayerConfig::default());
        let up = player.up(&world);
        let capsule = player.collider_with_height(feet, up, player.config.height);
        assert!(((capsule.half_segment + capsule.radius) * 2.0 - player.vox(2.0)).abs() < 1e-4);
        let expected_eye = player.vox(1.7) + Vec3::Z.dot(up) * player.vox(player.config.eye_forward);
        assert!(((player.eye(&world) - feet).dot(up) - expected_eye).abs() < 1e-3);
        let ceiling = (feet + up * player.vox(1.9)).floor().as_ivec3();
        world.set(ceiling, world.materials().require("anorthosite").unwrap());
        assert!(player.overlaps_height(&world, feet, up, player.config.height));
        assert!(!player.overlaps_height(&world, feet, up, player.config.crouch_height));
    }

    #[test]
    fn crouch_lowers_the_eye_on_the_ground_and_stands_up_on_release() {
        let (world, start) = stair_world();
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        for _ in 0..180 { player.update(&world, &PlayerInput::default(), 1.0 / 60.0); }
        assert!(player.grounded);
        let up = player.up(&world);
        let eye_height = |player: &Player| (player.eye(&world) - player.feet).dot(up);
        let standing = eye_height(&player);

        let crouch = PlayerInput { crouch: true, ..Default::default() };
        for _ in 0..60 { player.update(&world, &crouch, 1.0 / 60.0); }
        assert!(player.is_crouching() && player.grounded);
        let crouched = eye_height(&player);
        assert!(standing - crouched > player.vox(0.5), "eye barely moved: {standing} -> {crouched}");

        for _ in 0..60 { player.update(&world, &PlayerInput::default(), 1.0 / 60.0); }
        assert!(!player.is_crouching());
        assert!((eye_height(&player) - standing).abs() < player.vox(0.02));
    }

    #[test]
    fn crouch_is_ignored_in_the_air() {
        let (world, start) = stair_world();
        let mut player = Player::new(start + Vec3::Y * 20.0, Vec3::Z, PlayerConfig::default());
        let crouch = PlayerInput { crouch: true, ..Default::default() };
        player.update(&world, &crouch, 1.0 / 60.0);
        assert!(!player.grounded && !player.is_crouching());
    }

    #[test]
    fn small_voxel_stairs_keep_the_camera_smooth_and_feet_in_contact() {
        let (world, start) = stair_world();
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        for _ in 0..180 { player.update(&world, &PlayerInput::default(), 1.0 / 60.0); }
        assert!(player.grounded);
        player.take_landing_pressure_g();
        for _ in 0..120 { player.update(&world, &PlayerInput::default(), 1.0 / 60.0); }
        assert_eq!(player.take_landing_pressure_g(), 0.0, "idle must not keep excavating");
        let mut max_eye_rise = 0.0_f32;
        let mut max_body_rise = 0.0_f32;
        let mut contacts = 0;
        let mut previous_foot = 2;
        let mut grounded = 0;
        let mut collision_up = player.up(&world);
        for _ in 0..120 {
            let up = player.up(&world);
            collision_up = up;
            let (eye, feet) = (player.eye(&world), player.feet);
            player.update(&world, &PlayerInput { forward: 1.0, ..Default::default() }, 1.0 / 60.0);
            max_eye_rise = max_eye_rise.max((player.eye(&world) - eye).dot(up));
            max_body_rise = max_body_rise.max((player.feet - feet).dot(up));
            let contact = player.take_foot_pressure();
            if contact.feet != 0 {
                assert_eq!(contact.feet, previous_foot ^ 3, "walking contacts must alternate");
                previous_foot = contact.feet;
                contacts += 1;
            }
            grounded += usize::from(player.grounded);
        }
        assert!(player.feet.z > start.z + player.vox(player.config.walk_speed) * 2.0 * 0.8, "caught on small steps: {:?}", player.feet - start);
        assert!(max_body_rise < 1.1, "oversized step: {max_body_rise} voxels");
        assert!(max_eye_rise < 0.5 && max_eye_rise < max_body_rise * 0.9,
            "eye/body peak rise: {max_eye_rise}/{max_body_rise} voxels");
        assert!(grounded > 110, "bounced off the steps: grounded {grounded}/120");
        assert!((5..=12).contains(&contacts), "wrong footprint cadence: {contacts}");
        // Match the orientation used by the final integration step. Recomputing radial
        // up at the new feet rotates the capsule before the next collision solve.
        assert!(!player.overlaps(&world, player.feet, collision_up));
    }

    #[test]
    fn a_delayed_simulation_tick_keeps_one_foot_and_alternates_after_consumption() {
        let (world, start) = stair_world();
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        for _ in 0..180 { player.update(&world, &PlayerInput::default(), 1.0 / 60.0); }
        assert_eq!(player.take_foot_pressure().feet, 3, "a landing loads both soles");
        let walk = PlayerInput { forward: 1.0, ..Default::default() };
        for _ in 0..50 { player.update(&world, &walk, 1.0 / 60.0); }
        assert_eq!(player.take_foot_pressure().feet, 1, "queued walking must not merge the two soles");
        for _ in 0..50 { player.update(&world, &walk, 1.0 / 60.0); }
        assert_eq!(player.take_foot_pressure().feet, 2);
    }

    #[test]
    fn stepping_uses_only_required_height_and_cannot_climb_a_tall_wall() {
        let (mut world, start) = stair_world();
        let player = Player::new(start, Vec3::Z, PlayerConfig::default());
        let target = start + Vec3::new(0.0, -2.5, 0.0);
        let stepped = player.try_step(&world, target, Vec3::Y).unwrap();
        assert!((stepped.y - target.y - 0.5).abs() < 0.03, "excessive lift: {}", stepped.y - target.y);
        let rock = world.materials().require("anorthosite").unwrap();
        let base = target.floor().as_ivec3();
        for y in 0..50 {
            for x in -8..=8 { for z in -8..=8 { world.set(base + IVec3::new(x, y, z), rock); } }
        }
        assert!(player.try_step(&world, target, Vec3::Y).is_none(), "must not step through a wall");
    }

    #[test]
    fn player_capsule_does_not_change_with_walk_animation() {
        let world = small_world(96);
        let mut player = Player::new(world.center() + Vec3::Y * 100.0, Vec3::Z, PlayerConfig::default());
        let before = player.collider(&world);
        player.walk_amount = 1.0;
        player.walk_phase = 1.3;
        player.pitch = -1.0;
        let after = player.collider(&world);
        assert_eq!(before.center, after.center);
        assert_eq!(before.axis, after.axis);
        assert_eq!(before.radius, after.radius);
        assert_eq!(before.half_segment, after.half_segment);
        player.crouching = true;
        let crouched = player.collider(&world);
        assert!(crouched.half_segment < before.half_segment);
        let sole = |c: OrientedCapsule| c.center - c.axis * (c.radius + c.half_segment);
        assert!(sole(crouched).distance(sole(before)) < 0.0001);
    }

    #[test]
    fn standing_camera_stays_within_a_tenth_of_a_voxel() {
        let world = small_world(640);
        let dir = Vec3::new(0.05, 1.0, 0.08).normalize();
        let start = world.center() + dir * (world.generator().surface_radius(dir) + 12.0);
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        for _ in 0..600 {
            player.update(&world, &PlayerInput::default(), 1.0 / 60.0);
        }
        let (eye0, fwd0, up0) = (player.eye(&world), player.view_dir(&world), player.up(&world));
        let (mut dp, mut df, mut du) = (0.0f32, 0.0f32, 0.0f32);
        for _ in 0..600 {
            player.update(&world, &PlayerInput::default(), 1.0 / 60.0);
            dp = dp.max((player.eye(&world) - eye0).abs().max_element());
            df = df.max((player.view_dir(&world) - fwd0).abs().max_element());
            du = du.max((player.up(&world) - up0).abs().max_element());
            if std::env::var("TRACE").is_ok() {
                println!("g={} feet={:?} v={:?} off={:e}", player.grounded, player.feet, player.velocity, player.eye_offset);
            }
        }
        println!("standing drift: eye {dp:e} voxels, forward {df:e}, up {du:e}");
        assert!(dp < 0.1 && df < 1.7e-3 && du < 1.7e-3, "eye {dp}, forward {df}, up {du}");
    }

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
        assert!(
            player.pending_landing_pressure_g() > 0.75,
            "landing should produce a foot load"
        );
        let r = (player.feet - world.center()).length();
        assert!(
            (r - surface).abs() < 8.0,
            "feet at r={r}, surface ~{surface}"
        );
        assert!(
            !player.overlaps(&world, player.feet, player.up(&world)),
            "stuck inside terrain"
        );
    }

    #[test]
    fn landing_keeps_the_incoming_speed_and_clears_it_after_consumption() {
        let (world, start) = stair_world();
        let fall = |speed: f32, dt: f32| {
            let mut player = Player::new(start + Vec3::Y * 8.0, Vec3::Z, PlayerConfig::default());
            player.velocity = -Vec3::Y * (speed * vi_core::units::VOXELS_PER_METRE);
            for _ in 0..120 {
                player.update(&world, &PlayerInput::default(), dt);
                if player.grounded { break; }
            }
            assert!(player.grounded);
            let pressure = player.take_foot_pressure();
            assert_eq!(pressure.mass_kg, 100.0);
            assert_eq!(pressure.feet, 3);
            assert!(pressure.impact_speed_m_s >= speed * 0.98);
            assert_eq!(player.pending_foot_pressure().impact_speed_m_s, 0.0);
            assert_eq!(player.landing_count, 1, "audio event must survive consumption of soil pressure");
            assert!(player.last_landing_speed_m_s >= speed * 0.98);
            pressure.impact_speed_m_s
        };
        let slow = fall(4.0, 1.0 / 60.0);
        let fast = fall(10.0, 1.0 / 60.0);
        assert!(fast > slow * 2.0);
        for hz in [30.0, 120.0] {
            assert!((fall(4.0, 1.0 / hz) - slow).abs() < 0.15, "impact changed with frame rate");
        }
    }

    #[test]
    fn positive_mouse_x_turns_towards_screen_right() {
        let world = small_world(640);
        let start = world.center() + Vec3::Y * 200.0;
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        player.noclip = true;
        let screen_right = Vec3::Z.cross(Vec3::Y);
        player.update(
            &world,
            &PlayerInput {
                look: Vec2::new(0.3, 0.0),
                ..Default::default()
            },
            0.0,
        );
        assert!(
            player.heading.dot(screen_right) > 0.2,
            "heading {}",
            player.heading
        );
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
    fn confinement_tracks_mining_and_disappears_without_mass() {
        let mut world = small_world(640);
        let initial_limit = world.boundary_radius();
        let center = world.center();
        let mass = world.body().mass_kg();
        world.body_mut().add_mass(center, -0.75 * mass);
        world.body_mut().refresh();
        let mut player = Player::new(center + Vec3::Y * initial_limit, Vec3::Z, PlayerConfig::default());
        player.velocity = Vec3::Y * 10.0 + Vec3::X * 3.0;
        player.confine(&world);
        assert!(((player.feet - center).length() / initial_limit - 0.5).abs() < 1e-6);
        assert_eq!(player.velocity, Vec3::X * 3.0);

        world.body_mut().add_mass(center, -0.25 * mass);
        world.body_mut().refresh();
        player.feet = center + Vec3::Y * initial_limit * 2.0;
        player.velocity = Vec3::Y * 10.0;
        let start = player.feet;
        player.confine(&world);
        assert_eq!(player.feet, start);
        assert_eq!(player.velocity, Vec3::Y * 10.0);
        player.noclip = true;
        player.update(&world, &PlayerInput { up: 1.0, ..Default::default() }, 1.0 / 60.0);
        assert!(player.feet.is_finite() && player.velocity.is_finite());
        assert!((player.feet - center).length() > initial_limit);
    }

    #[test]
    fn flight_stops_where_gravity_falls_to_a_thousandth() {
        let world = small_world(640);
        let limit = world.boundary_radius();
        let surface_g = world.body().reference_gravity();
        // The limit sits where the intact moon pulls with 0.1% of its surface gravity.
        let pull = world.body().sphere_gravity().accel(limit);
        assert!((pull / surface_g - 0.001).abs() < 1e-4, "pull at limit {pull}");

        let mut player = Player::new(world.center() + Vec3::Y * limit * 0.5, Vec3::Z, PlayerConfig::default());
        player.noclip = true;
        player.pitch = -1.5;
        let climb = PlayerInput { up: 1.0, sprint: true, ..Default::default() };
        for _ in 0..3000 {
            player.update(&world, &climb, 1.0 / 60.0);
        }
        let r = (player.feet - world.center()).length();
        assert!((r - limit).abs() < limit * 1e-3, "flew to {r}, limit {limit}");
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
        let walk = PlayerInput {
            forward: 1.0,
            ..Default::default()
        };
        let from = player.feet;
        for _ in 0..240 {
            player.update(&world, &walk, 1.0 / 60.0);
        }
        assert!((player.feet - from).length() > 8.0, "did not move");
        assert!(!player.overlaps(&world, player.feet, player.up(&world)));
    }

    /// Highest point reached by a jump, voxels above the standing spot.
    fn jump_apex(world: &mut VoxelWorld) -> f32 {
        let dir = Vec3::new(0.05, 1.0, 0.08).normalize();
        let start = world.center() + dir * (world.generator().surface_radius(dir) + 6.0);
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        for _ in 0..300 {
            player.update(world, &PlayerInput::default(), 1.0 / 60.0);
        }
        assert!(player.grounded, "never landed");
        let (stand, up) = (player.feet, player.up(world));
        assert_eq!(player.jump_count, 0);
        player.update(
            world,
            &PlayerInput {
                jump: true,
                ..Default::default()
            },
            1.0 / 60.0,
        );
        assert_eq!(player.jump_count, 1, "the real takeoff must emit one jump event");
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
        // Compare the jump in metres so this check follows the world voxel scale.
        let normal_m = normal * vi_core::units::WORLD_VOXEL_SIZE_M;
        assert!((1.0..1.8).contains(&normal_m), "normal jump apex {normal_m} m");

        let mass = world.body().intact_mass_kg();
        let center = world.center();
        world.body_mut().add_mass(center, -0.9 * mass);
        world.body_mut().tick(0.0);
        let light = jump_apex(&mut world);
        assert!(
            light > normal * 2.5,
            "weak-gravity jump {light} vs {normal}"
        );
    }

    /// A player standing on the surface of the test moon.
    fn grounded_player(world: &VoxelWorld) -> Player {
        let dir = Vec3::new(0.05, 1.0, 0.08).normalize();
        let start = world.center() + dir * (world.generator().surface_radius(dir) + 6.0);
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        for _ in 0..300 {
            player.update(world, &PlayerInput::default(), 1.0 / 60.0);
        }
        assert!(player.grounded, "never landed");
        player
    }

    #[test]
    fn the_jetpack_lifts_in_the_air_fills_a_gauge_and_cools_in_fifteen_seconds() {
        let world = moon_world(640);
        let mut player = grounded_player(&world);
        // Without a jetpack Space in the air does nothing.
        player.update(&world, &PlayerInput { jump: true, ..Default::default() }, 1.0 / 60.0);
        for _ in 0..30 {
            player.update(&world, &PlayerInput { jump: true, ..Default::default() }, 1.0 / 60.0);
            assert!(!player.jetting() && player.jet_heat() == 0.0, "thrust without a jetpack");
        }
        let mut player = grounded_player(&world);
        player.jetpack = Some(Jetpack { fill_s: 3.5, lift_m_s2: 3.0, max_rise_m_s: 4.5 });
        let up = player.up(&world);
        let stand = player.feet;
        let dt = 1.0 / 60.0;
        // Jump and keep Space held: the jump's own press must not fire the jetpack.
        for _ in 0..20 {
            player.update(&world, &PlayerInput { jump: true, ..Default::default() }, dt);
            assert!(!player.jetting() && player.jet_heat() == 0.0, "held Space from the ground fired the jetpack");
        }
        // Release, then press Space again in the air.
        player.update(&world, &PlayerInput::default(), dt);
        assert!(!player.grounded, "landed before the second press");
        let mut peak = 0.0f32;
        let mut locked_at = None;
        for tick in 0..(10.0 / dt) as usize {
            player.update(&world, &PlayerInput { jump: true, ..Default::default() }, dt);
            peak = peak.max((player.feet - stand).dot(up) / vi_core::units::VOXELS_PER_METRE);
            if locked_at.is_none() && player.jet_locked() {
                locked_at = Some(tick as f32 * dt);
            }
        }
        let locked_at = locked_at.expect("the gauge never overloaded");
        assert!((3.0..3.7).contains(&locked_at), "overloaded after {locked_at} s");
        assert!(peak > 4.0, "the jetpack only reached {peak} m (a plain jump is 1.4 m)");
        // Once overloaded, thrust stays disabled until the gauge is back at zero.
        assert!(player.jet_locked() || player.grounded);
        while !player.grounded {
            let heat = player.jet_heat();
            player.update(&world, &PlayerInput::default(), dt);
            assert_eq!(player.jet_heat(), heat, "cooled in the air before touching the ground");
        }
        let heat_on_landing = player.jet_heat();
        let mut cooled = 0.0;
        while player.jet_heat() > 0.0 && cooled < 20.0 {
            player.update(&world, &PlayerInput::default(), dt);
            assert!(!player.jetting(), "thrust while overloaded");
            cooled += dt;
        }
        let expected = heat_on_landing * JET_COOL_S;
        assert!((cooled - expected).abs() < 0.1, "cooled in {cooled} s, expected {expected} s");
        assert!(!player.jet_locked());
    }

    fn falling_player(world: &VoxelWorld, direction: Vec3, clearance_m: f32) -> Player {
        let direction = direction.normalize();
        let start = world.center() + direction * (world.generator().surface_radius(direction) + 60.0);
        let hit = vi_world::raycast(world, start, -direction, 120.0).expect("surface under test drop");
        let mut player = Player::new(hit.point + direction * (clearance_m * vi_core::units::VOXELS_PER_METRE),
            direction.any_orthonormal_vector(), PlayerConfig::default());
        player.jetpack = Some(Jetpack { fill_s: 3.5, lift_m_s2: 3.0, max_rise_m_s: 4.5 });
        player.velocity = -player.up(world) * 5.0;
        player
    }

    #[test]
    fn free_fall_arms_flight_without_a_jump_only_above_two_metres() {
        let world = moon_world(640);
        let dt = 1.0 / 60.0;
        let space = PlayerInput { jump: true, ..Default::default() };
        let shift = PlayerInput { sprint: true, forward: 1.0, ..Default::default() };
        let ctrl = PlayerInput { crouch: true, ..Default::default() };
        // Sample actual terrain in several gravity directions, rather than a
        // world-Y height check or the nominal radius of the generated moon.
        for direction in [Vec3::Y, Vec3::NEG_X, Vec3::new(0.5, -0.3, 0.8)] {
            for (height, near) in [(1.8, true), (2.2, false)] {
                for (input, is_space) in [(space, true), (shift, false), (ctrl, false)] {
                    let mut player = falling_player(&world, direction, height);
                    let up = player.up(&world);
                    assert_eq!(player.ground_within_jet_clearance(&world, up), near);
                    player.update(&world, &input, dt);
                    assert!(!player.grounded);
                    assert_eq!(player.jetting(), !near);
                    assert_eq!(player.jet_heat() > 0.0, !near);
                    assert_eq!(player.jump_count, u64::from(near && is_space));
                    if !near && is_space {
                        // No fabricated jump impulse overrides the fall velocity.
                        assert!(player.velocity.dot(up) < 0.0);
                    }
                }
            }
        }
        // Shift is still a movement modifier, not automatic upward thrust.
        let mut still = falling_player(&world, Vec3::Y, 3.0);
        still.update(&world, &PlayerInput { sprint: true, ..Default::default() }, dt);
        assert!(!still.jetting() && still.jump_count == 0 && still.jet_heat() == 0.0);

        let mut locked = falling_player(&world, Vec3::Y, 3.0);
        locked.restore_jet(1.0, true);
        locked.update(&world, &space, dt);
        assert!(!locked.jetting() && locked.jet_locked() && locked.jet_heat() == 1.0);
        assert_eq!(locked.jump_count, 0, "an overloaded jetpack must not fake a jump in free fall");
    }

    #[test]
    fn held_space_or_sprint_can_activate_after_leaving_ground() {
        let world = moon_world(640);
        let dt = 1.0 / 60.0;
        for input in [PlayerInput { jump: true, ..Default::default() },
            PlayerInput { sprint: true, forward: 1.0, ..Default::default() }] {
            let mut player = grounded_player(&world);
            player.jetpack = falling_player(&world, Vec3::Y, 3.0).jetpack;
            // Keep Space down for an entire old jump, or keep sprint held on
            // the ground. In either case the next drop is not a new key press.
            player.update(&world, &input, dt);
            for _ in 0..300 {
                if player.grounded { break; }
                player.update(&world, &input, dt);
                assert!(!player.jetting());
            }
            assert!(player.grounded && !player.jet_armed);
            let jumps = player.jump_count;
            player.feet = falling_player(&world, Vec3::Y, 3.0).feet;
            player.apply_impulse_m_s(-player.up(&world));
            player.update(&world, &input, dt);
            assert!(player.jetting() && player.jet_heat() > 0.0);
            assert_eq!(player.jump_count, jumps);
        }
    }

    #[test]
    fn model_supports_count_towards_the_two_metre_clearance() {
        let world = small_world(32);
        let dt = 1.0 / 60.0;
        let input = PlayerInput { sprint: true, forward: 1.0, ..Default::default() };
        for direction in [Vec3::Y, Vec3::NEG_Z, Vec3::new(0.2, 0.4, -0.9).normalize()] {
            for height_m in [1.5, 2.0, 2.1] {
                for wheel in [false, true] {
                    let feet = world.center() + direction * 100.0;
                    let mut player = Player::new(feet, direction.any_orthonormal_vector(), PlayerConfig::default());
                    let up = player.up(&world);
                    let side = up.any_orthonormal_vector();
                    let height = player.vox(height_m);
                    player.jetpack = Some(Jetpack { fill_s: 3.5, lift_m_s2: 3.0, max_rise_m_s: 4.5 });
                    player.velocity = -up * 5.0;
                    assert!(vi_world::raycast(&world, feet, -up, player.vox(2.0)).is_none());
                    if wheel {
                        player.set_wheel_colliders(vec![OrientedCylinder {
                            center: feet - up * (height + 5.0), axis: side, radius: 5.0, half_height: 4.0,
                        }]);
                    } else {
                        player.set_building_colliders(vec![OrientedBox {
                            center: feet - up * (height + 1.0),
                            axes: [side, up, side.cross(up)], half: Vec3::new(6.0, 1.0, 6.0),
                        }]);
                    }
                    let near = height_m <= 2.0;
                    assert_eq!(player.ground_within_jet_clearance(&world, up), near,
                        "direction={direction:?}, height={height_m}, wheel={wheel}");
                    player.update(&world, &input, dt);
                    assert_eq!(player.jetting(), !near);
                    assert_eq!(player.jump_count, 0);
                }
            }
        }
    }

    #[test]
    fn held_jump_does_not_arm_thrust_at_high_apex_under_weak_gravity() {
        let mut world = moon_world(640);
        let mass = world.body().intact_mass_kg();
        let center = world.center();
        world.body_mut().add_mass(center, -0.8 * mass);
        world.body_mut().tick(0.0);
        let mut player = grounded_player(&world);
        player.jetpack = Some(Jetpack { fill_s: 3.5, lift_m_s2: 3.0, max_rise_m_s: 4.5 });
        let (stand, up) = (player.feet, player.up(&world));
        let dt = 1.0 / 60.0;
        let space = PlayerInput { jump: true, ..Default::default() };
        player.update(&world, &space, dt);
        let mut peak_m = 0.0_f32;
        for _ in 0..1800 {
            player.update(&world, &space, dt);
            peak_m = peak_m.max((player.feet - stand).dot(up) * vi_core::units::WORLD_VOXEL_SIZE_M);
            assert!(!player.jetting() && player.jet_heat() == 0.0);
            if player.grounded { break; }
        }
        assert!(peak_m > 2.2, "weak-gravity jump apex {peak_m} m did not cross the clearance limit");
        assert_eq!(player.jump_count, 1);
    }

    #[test]
    fn free_fall_activation_matches_with_terrain_resident_or_procedural() {
        let mut world = moon_world(640);
        let dt = 1.0 / 60.0;
        let input = PlayerInput { jump: true, ..Default::default() };
        let mut a = falling_player(&world, Vec3::new(0.3, 1.0, 0.6), 2.5);
        let mut b = falling_player(&world, Vec3::new(0.3, 1.0, 0.6), 2.5);
        for _ in 0..12 { a.update(&world, &input, dt); }
        let extent = Vec3::splat(35.0);
        world.prepare_region(b.feet - extent, b.feet + extent);
        for _ in 0..12 { b.update(&world, &input, dt); }
        assert_eq!(a.feet, b.feet);
        assert_eq!(a.velocity, b.velocity);
        assert_eq!(a.jet_heat(), b.jet_heat());
        assert_eq!(a.jetting(), b.jetting());
        assert_eq!(a.jump_count, b.jump_count);
    }

    #[test]
    fn only_space_jumps_and_flight_keys_need_a_jump_when_near_ground() {
        let world = moon_world(640);
        let dt = 1.0 / 60.0;
        let space = PlayerInput { jump: true, ..Default::default() };
        let shift = PlayerInput { sprint: true, forward: 1.0, ..Default::default() };
        let ctrl = PlayerInput { crouch: true, ..Default::default() };
        for airborne in [false, true] {
            for thrust in [space, shift, ctrl] {
                let mut player = grounded_player(&world);
                let up = player.up(&world);
                player.jetpack = Some(Jetpack { fill_s: 3.5, lift_m_s2: 3.0, max_rise_m_s: 4.5 });
                if airborne {
                    player.feet += up * 6.0;
                    player.apply_impulse_m_s(-up);
                }
                for modifier in [ctrl, shift] {
                    player.update(&world, &modifier, dt);
                    assert_eq!(player.jump_count, 0);
                    assert_eq!(player.grounded, !airborne);
                    assert!(!player.jetting() && player.jet_heat() == 0.0);
                }
                player.update(&world, &space, dt);
                assert_eq!(player.jump_count, 1);
                assert!(!player.grounded && player.velocity.dot(up) > 0.0);
                player.update(&world, &space, dt);
                assert!(!player.jetting() && player.jet_heat() == 0.0);
                player.update(&world, &PlayerInput::default(), dt);
                player.update(&world, &thrust, dt);
                assert!(player.jetting() && player.jet_heat() > 0.0);
                assert_eq!(player.jump_count, 1);

                for _ in 0..300 {
                    player.update(&world, &PlayerInput::default(), dt);
                    if player.grounded { break; }
                }
                assert!(player.grounded);
                player.update(&world, &shift, dt);
                assert_eq!(player.jump_count, 1);
                assert!(!player.jetting());
                player.update(&world, &space, dt);
                assert_eq!(player.jump_count, 2);
                assert!(!player.jetting());
            }
        }
    }

    #[test]
    fn jetpack_heat_is_preserved_until_the_ground_is_touched_and_in_noclip() {
        let world = moon_world(640);
        let mut player = grounded_player(&world);
        let dt = 1.0 / 60.0;
        player.jet_heat = 0.5;
        player.jet_recharging = false;
        player.update(&world, &PlayerInput { jump: true, ..Default::default() }, dt);
        assert_eq!(player.jet_heat(), 0.5, "cooled while jumping");
        for _ in 0..30 {
            player.update(&world, &PlayerInput::default(), dt);
            assert!(!player.grounded);
            assert_eq!(player.jet_heat(), 0.5, "cooled without thrust in the air");
        }
        player.jet_locked = true;
        player.noclip = true;
        player.update(&world, &PlayerInput::default(), dt);
        assert_eq!(player.jet_heat(), 0.5);
        assert!(player.jet_locked());
    }

    #[test]
    fn jetpack_recharge_starts_on_the_ground_continues_in_the_air_and_stops_on_thrust() {
        let world = moon_world(640);
        let mut player = grounded_player(&world);
        player.jetpack = Some(Jetpack { fill_s: 3.5, lift_m_s2: 3.0, max_rise_m_s: 4.5 });
        let dt = 1.0 / 60.0;
        player.jet_heat = 0.5;
        // Touch the ground, then jump: the gauge keeps cooling in the air.
        player.update(&world, &PlayerInput::default(), dt);
        player.update(&world, &PlayerInput { jump: true, ..Default::default() }, dt);
        let mut heat = player.jet_heat();
        for _ in 0..20 {
            player.update(&world, &PlayerInput::default(), dt);
            assert!(!player.grounded);
            assert!(player.jet_heat() < heat, "no recharge in the air after touching the ground");
            heat = player.jet_heat();
        }
        // Thrust stops the recharge until the ground is touched again.
        player.update(&world, &PlayerInput { jump: true, ..Default::default() }, dt);
        assert!(player.jetting());
        heat = player.jet_heat();
        for _ in 0..10 {
            player.update(&world, &PlayerInput::default(), dt);
            if player.grounded {
                break;
            }
            assert_eq!(player.jet_heat(), heat, "recharged after thrust without touching the ground");
        }
    }

    #[test]
    fn jetpack_descends_with_crouch_and_heats_only_when_unlocked() {
        let world = moon_world(640);
        let mut player = grounded_player(&world);
        let dt = 1.0 / 60.0;
        player.update(&world, &PlayerInput { jump: true, ..Default::default() }, dt);
        let mut without_jet = player;
        let mut with_jet = grounded_player(&world);
        with_jet.update(&world, &PlayerInput { jump: true, ..Default::default() }, dt);
        with_jet.jetpack = Some(Jetpack { fill_s: 3.5, lift_m_s2: 3.0, max_rise_m_s: 4.5 });
        let down = PlayerInput { crouch: true, ..Default::default() };
        without_jet.update(&world, &down, dt);
        with_jet.update(&world, &down, dt);
        let up = with_jet.up(&world);
        assert!(with_jet.velocity.dot(up) < without_jet.velocity.dot(up));
        assert!(with_jet.jetting() && with_jet.jet_heat() > 0.0);
        assert!(!without_jet.jetting() && without_jet.jet_heat() == 0.0);
    }

    #[test]
    fn shift_thrusts_along_the_view_and_leans_only_the_body() {
        let world = moon_world(640);
        let jet = Jetpack { fill_s: 3.5, lift_m_s2: 3.0, max_rise_m_s: 4.5 };
        let dt = 1.0 / 60.0;
        let mpv = vi_core::units::VOXELS_PER_METRE;
        // Without a jetpack, Shift still only sprints.
        let mut player = grounded_player(&world);
        player.update(&world, &PlayerInput { sprint: true, ..Default::default() }, dt);
        assert!(player.grounded && !player.jetting() && player.jet_dash == 0.0);
        // Looking 30 degrees up, Shift gains speed along the view, not along the heading only.
        let mut dash = grounded_player(&world);
        dash.jetpack = Some(jet);
        dash.pitch = 0.5;
        dash.update(&world, &PlayerInput { jump: true, ..Default::default() }, dt);
        let up = dash.up(&world);
        let view = dash.view_dir(&world);
        let before = dash.velocity.dot(view) / mpv;
        for _ in 0..60 {
            dash.update(&world, &PlayerInput { sprint: true, forward: 1.0, ..Default::default() }, dt);
        }
        assert!(dash.jetting());
        assert!(dash.velocity.dot(view) / mpv > before + 2.0, "dash gained only {} m/s", dash.velocity.dot(view) / mpv - before);
        assert!(dash.velocity.dot(up) > 0.0, "looking up must climb");
        // The camera never tilts; the body leans toward the acceleration.
        assert!((dash.view_dir(&world).dot(dash.up(&world)).asin() - 0.5).abs() < 0.01);
        assert!(dash.body_up(&world).dot(up) < 0.999);
        let lean_dir = dash.body_up(&world) - up * dash.body_up(&world).dot(up);
        assert!(lean_dir.dot(dash.heading) > 0.0, "body must lean forward");
        // Shift+Space adds the vertical axis: more climb than Shift alone.
        let mut both = grounded_player(&world);
        both.jetpack = Some(jet);
        both.pitch = 0.0;
        let mut flat = grounded_player(&world);
        flat.jetpack = Some(jet);
        flat.pitch = 0.0;
        for p in [&mut both, &mut flat] {
            p.update(&world, &PlayerInput { jump: true, ..Default::default() }, dt);
            p.update(&world, &PlayerInput::default(), dt);
        }
        for _ in 0..30 {
            both.update(&world, &PlayerInput { sprint: true, forward: 1.0, jump: true, ..Default::default() }, dt);
            flat.update(&world, &PlayerInput { sprint: true, forward: 1.0, ..Default::default() }, dt);
        }
        assert!(both.velocity.dot(up) > flat.velocity.dot(up) + 0.5 * mpv);
        // Shift alone, without a movement key, does not fire the jetpack.
        let mut still = grounded_player(&world);
        still.jetpack = Some(jet);
        still.update(&world, &PlayerInput { jump: true, ..Default::default() }, dt);
        still.update(&world, &PlayerInput::default(), dt);
        for _ in 0..30 {
            still.update(&world, &PlayerInput { sprint: true, ..Default::default() }, dt);
        }
        assert!(!still.jetting() && !still.jet_dashing() && still.jet_heat() == 0.0);
        // Sideways keys thrust sideways.
        let right = still.heading.cross(still.up(&world));
        let before = still.velocity.dot(right);
        for _ in 0..30 {
            still.update(&world, &PlayerInput { sprint: true, right: 1.0, ..Default::default() }, dt);
        }
        assert!(still.jet_dashing() && still.velocity.dot(right) - before > 1.0 * mpv);
        // Releasing Shift levels the body.
        for _ in 0..60 {
            dash.update(&world, &PlayerInput::default(), dt);
        }
        assert!(dash.body_up(&world).dot(dash.up(&world)) > 0.999);
    }

    #[test]
    fn using_a_tool_slows_walking_and_cancels_sprint() {
        let (world, start) = stair_world();
        let peak_speed = |input: PlayerInput| {
            let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
            for _ in 0..300 {
                player.update(&world, &PlayerInput::default(), 1.0 / 60.0);
            }
            let mut peak = 0.0f32;
            for _ in 0..12 {
                player.update(&world, &input, 1.0 / 60.0);
                let up = player.up(&world);
                peak = peak.max((player.velocity - up * player.velocity.dot(up)).length() / vi_core::units::VOXELS_PER_METRE);
            }
            peak
        };
        let config = PlayerConfig::default();
        let walk = peak_speed(PlayerInput { forward: 1.0, ..Default::default() });
        let sprint = peak_speed(PlayerInput { forward: 1.0, sprint: true, ..Default::default() });
        let using = peak_speed(PlayerInput { forward: 1.0, using_tool: true, ..Default::default() });
        let using_sprint = peak_speed(PlayerInput { forward: 1.0, sprint: true, using_tool: true, ..Default::default() });
        assert!(sprint > walk * 1.2, "sprint {sprint} vs walk {walk}");
        assert!(using <= config.walk_speed * config.tool_use_speed_multiplier + 1e-3, "using {using} m/s");
        assert!(using < walk * 0.8, "using {using} vs walk {walk}");
        assert!((using_sprint - using).abs() < 1e-3, "sprint changed the speed while using a tool: {using_sprint} vs {using}");
        // Without use nothing changes.
        assert!(walk <= config.walk_speed + 1e-3 && walk > 0.8 * config.walk_speed, "walk {walk}");
    }

    #[test]
    fn walking_starts_and_stops_with_the_keys() {
        // Acceleration is measured on the flat approach, independently of random terrain steps.
        let (world, start) = stair_world();
        let mut player = Player::new(start, Vec3::Z, PlayerConfig::default());
        for _ in 0..300 {
            player.update(&world, &PlayerInput::default(), 1.0 / 60.0);
        }
        let ground_speed = |p: &Player| {
            let up = p.up(&world);
            (p.velocity - up * p.velocity.dot(up)).length() / vi_core::units::VOXELS_PER_METRE
        };
        let walk = PlayerInput { forward: 1.0, ..Default::default() };
        for _ in 0..6 {
            player.update(&world, &walk, 1.0 / 60.0);
        }
        assert!(ground_speed(&player) > 0.8 * player.config.walk_speed, "slow to start: {}", ground_speed(&player));
        for _ in 0..6 {
            player.update(&world, &PlayerInput::default(), 1.0 / 60.0);
        }
        assert!(ground_speed(&player) < 0.05 * player.config.walk_speed, "keeps sliding: {}", ground_speed(&player));
    }
}
