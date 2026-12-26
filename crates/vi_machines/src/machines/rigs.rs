//! Tick-driven equipment. Positions are in voxels, tool dimensions in local metres.
//! The digging face is -Z, leaving the +Z side free for unloading.
use super::*;
use glam::Vec2;

#[cfg(test)]
mod tests;

pub(super) const CAPACITY: u32 = 100_000;
pub const EXCAVATOR_OUTER_RADIUS_M: f32 = 39.0;
pub const EXCAVATOR_INNER_RADIUS_M: f32 = 23.75;
const OUTER: f32 = EXCAVATOR_OUTER_RADIUS_M;
const INNER: f32 = EXCAVATOR_INNER_RADIUS_M;
pub(super) const EXCAVATOR_DEPTH_M: f32 = 15.0;
// Authored wheel mesh (axle X, radial YZ): solid ring r=5.237,
// |x|<=1.473; tapered hub reaches |x|=2.129 at r=4.36. Scoop lips
// reach r=6.827 with |x|<=0.753. Use inscribed dimensions, not the GLB AABB.
pub(super) const EXCAVATOR_CUTTER_HALF_M: f32 = 0.73;
const EXCAVATOR_WHEEL_RADIUS_M: f32 = 6.70;
const EXCAVATOR_CORE_RADIUS_M: f32 = 5.10;
const EXCAVATOR_BUCKET_DEPTH_M: f32 = EXCAVATOR_WHEEL_RADIUS_M - EXCAVATOR_CORE_RADIUS_M;
pub(crate) fn wheel_core_radius(scale: f32) -> f32 { EXCAVATOR_CORE_RADIUS_M * scale }
pub(crate) fn wheel_core_half_width(scale: f32) -> f32 { 1.47 * scale }
pub(crate) fn wheel_hub_radius(scale: f32) -> f32 { 4.30 * scale }
pub(crate) fn wheel_hub_half_width(scale: f32) -> f32 { 2.10 * scale }
pub(crate) fn wheel_center_height(scale: f32) -> f32 { 5.94 * scale }
fn wheel_core_contains(p: Vec3, scale: f32) -> bool {
    let r2 = p.y*p.y + p.z*p.z;
    (p.x.abs() <= wheel_core_half_width(scale) && r2 < wheel_core_radius(scale).powi(2))
        || (p.x.abs() <= wheel_hub_half_width(scale) && r2 < wheel_hub_radius(scale).powi(2))
}
fn wheel_cut_contains(p: Vec3, scale: f32) -> bool {
    let axial = p.x.abs();
    if axial > EXCAVATOR_CUTTER_HALF_M * scale { return false; }
    let r2 = p.y*p.y + p.z*p.z;
    if r2 < wheel_core_radius(scale).powi(2) || r2 > wheel_radius(scale).powi(2) { return false; }
    // The lip is narrower than its root. The centre of the scoop does
    // not need a square root; keep the usual scanner path cheap.
    if axial <= 0.50 * scale { return true; }
    let radius = r2.sqrt();
    let lip_width = (0.73-0.23*((radius/scale-6.25)/0.45).clamp(0.0,1.0))*scale;
    axial <= lip_width
}
const EXCAVATOR_RAISE_M: f32 = 6.0;
const EXCAVATOR_SWEEP_STEPS: u16 = vi_core::determinism::TICKS_PER_SECOND as u16 * 60;
// One full revolution per simulated minute.
const EXCAVATOR_TURN_STEP: f32 = std::f32::consts::TAU / EXCAVATOR_SWEEP_STEPS as f32;
/// The wheel's authored mesh has sixteen physical scoops, evenly spaced by 22.5 degrees.
pub const EXCAVATOR_BUCKET_COUNT: usize = 16;
const BUCKETS: u64 = EXCAVATOR_BUCKET_COUNT as u64;
// The old sixteen-sector save format scheduled fixed-phase discharge. Retain the
// offset only to recover its physical slot when loading that save.
const LEGACY_DISCHARGE_SECTORS: u64 = 9;
// The two authored digging clips share this arm pivot and lateral wheel offset
// (measured in source GLB metres). The model pose aligns the wheel centre to
// the requested radius and height, so the chute follows the arm direction.
const ARM_PIVOT_X: f64 = 2.705_534;
const ARM_PIVOT_Y: f64 = 27.530_676;
const ARM_PIVOT_Z: f64 = -0.158_976;
const WHEEL_TICKS: u64 = 6 * vi_core::determinism::TICKS_PER_SECOND as u64;
const WHEEL_SUBTICKS: u32 = 1024;
const REVOLUTION_SUBTICKS: i128 = WHEEL_TICKS as i128 * WHEEL_SUBTICKS as i128;
const EXCAVATION_PLAN_GEOMETRY: u8 = 3;
// Asset-space phase of the first physical scoop. The game places the GLB with
// a half-turn about Y, so local contact coordinates mirror its angular sign.
const SCOOP_ANGLE: f32 = std::f32::consts::TAU / BUCKETS as f32;
const SCOOP_ZERO: f32 = std::f32::consts::PI + SCOOP_ANGLE * 0.5 - 0.059_252_2;

fn tooth_sweep_contains(p: Vec3, scale: f32, spin: f32, step: f32) -> bool {
    if !wheel_cut_contains(p, scale) { return false; }
    let radius = Vec2::new(p.y, p.z).length() / scale;
    // Conservative angular envelopes sampled from the actual GLB mesh in
    // radial bands (source triangle surfaces, with ~0.02 rad edge margin).
    // The solid root at r=5.1..5.25 is continuous; outer gaps widen towards
    // the scoop tips. This is a fitted polar envelope, not mesh collision.
    let (start,width) = if radius < 5.25 { return true; }
        else if radius < 5.5 {(-0.006,0.365)}
        else if radius < 5.75 {(0.367,0.351)}
        else if radius < 6.0 {(0.347,0.340)}
        else if radius < 6.25 {(0.330,0.321)}
        else if radius < 6.5 {(0.315,0.300)}
        else {(0.296,0.249)};
    let angle = -p.z.atan2(p.y) - SCOOP_ZERO + spin;
    let relative = (angle-start).rem_euclid(SCOOP_ANGLE);
    // Angle increases as the wheel rotates; test the entire angular interval
    // against a conservatively enlarged lip, including the wrap to the next.
    relative <= width || relative + step >= SCOOP_ANGLE
}

/// Walk only relevant, nonempty bricks instead of testing every cell of a
/// rotated wheel's world-space AABB. The broad phase is conservative; the
/// final centre-in-OBB predicate is unchanged from `iter_obb_cells`.
/// The visitor may stop early for a pure existence query (core collisions).
/// Callers spending work/cargo MUST sort accepted contacts by world z/y/x.
fn visit_wheel_terrain<T>(
    world: &VoxelWorld,
    obb: &Obb,
    shape: impl Fn(IVec3) -> Option<T>,
    mut visit: impl FnMut(IVec3, MaterialId, T) -> bool,
) -> bool {
    let half = obb.half_extents;
    let reach = (obb.rotation * Vec3::new(half.x, 0.0, 0.0)).abs()
        + (obb.rotation * Vec3::new(0.0, half.y, 0.0)).abs()
        + (obb.rotation * Vec3::new(0.0, 0.0, half.z)).abs();
    let lo = (obb.center - reach).floor().as_ivec3();
    let hi = (obb.center + reach).floor().as_ivec3();
    let inv = obb.rotation.inverse();
    let local_limit = half + Vec3::splat(SEAM_TOLERANCE);
    // The local extent of an 8-cube's voxel centres (3.5 in each axis).
    // One extra voxel is deliberately conservative, including floating point
    // rounding at the world's largest supported coordinates.
    let brick_extent = (inv * Vec3::X).abs() * 3.5
        + (inv * Vec3::Y).abs() * 3.5
        + (inv * Vec3::Z).abs() * 3.5 + Vec3::ONE;
    let brick_lo = lo.div_euclid(IVec3::splat(8));
    let brick_hi = hi.div_euclid(IVec3::splat(8));
    let terrain = |id| id != AIR && !world.materials().is_machine(id);
    for bz in brick_lo.z..=brick_hi.z {
        for by in brick_lo.y..=brick_hi.y {
            for bx in brick_lo.x..=brick_hi.x {
                let base = IVec3::new(bx, by, bz) * 8;
                let centre = inv * (base.as_vec3() + Vec3::splat(4.0) - obb.center);
                if centre.abs().cmpgt(local_limit + brick_extent).any() { continue; }
                let view = world.brick_view(base);
                if matches!(&view, vi_world::BrickView::Uniform(id) if !terrain(*id)) { continue; }
                let mut archive = [AIR; 512];
                let archived = matches!(&view, vi_world::BrickView::Unknown)
                    && world.copy_archived_brick(base, &mut archive);
                let start = base.max(lo);
                let end = (base + IVec3::splat(7)).min(hi);
                for z in start.z..=end.z {
                    for y in start.y..=end.y {
                        for x in start.x..=end.x {
                            let cell = IVec3::new(x, y, z);
                            let offset = cell - base;
                            let index = (offset.x + offset.y * 8 + offset.z * 64) as usize;
                            let known = match &view {
                                vi_world::BrickView::Uniform(id) => Some(*id),
                                vi_world::BrickView::Dense(ids) => Some(ids[index]),
                                vi_world::BrickView::Unknown if archived => Some(archive[index]),
                                vi_world::BrickView::Unknown => None,
                            };
                            if known == Some(AIR) { continue; }
                            let local = inv * (cell.as_vec3() + Vec3::splat(0.5) - obb.center);
                            if !local.abs().cmple(local_limit).all() { continue; }
                            let Some(contact) = shape(cell) else { continue };
                            let id = known.unwrap_or_else(|| world.get(cell));
                            // A known uniform brick was already accepted above.
                            if !matches!(&view, vi_world::BrickView::Uniform(_)) && !terrain(id) { continue; }
                            if visit(cell, id, contact) { return true; }
                        }
                    }
                }
            }
        }
    }
    false
}

fn contact_key(cell: IVec3) -> (i32, i32, i32) { (cell.z, cell.y, cell.x) }

fn resisted_wheel_rate(hardness: f32) -> u32 {
    (WHEEL_SUBTICKS as f32 * 0.5 / hardness.max(0.5)).round().max(1.0) as u32
}

fn wheel_step_angle(rate: u32) -> f32 {
    std::f32::consts::TAU * rate as f32 / REVOLUTION_SUBTICKS as f32
}

#[derive(Clone, Copy, Debug)]
struct ExcavatorPresentation {
    yaw: f32,
    radius_m: f32,
    depth_m: f32,
    wheel_subticks: i128,
}

const SCAN_BRICK_LIMIT: u32 = 1024;
const SCAN_REGION_BRICKS_PER_TICK: u32 = 32;
const MOVE_INTERVAL: u8 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RigControl {
    pub turn: i8,
    pub drive: i8,
    pub dig: bool,
    #[serde(default)]
    pub vertical: i8,
}

/// The visible contents of one physical scoop. Its material is the last source
/// voxel actually removed into that scoop, while fill uses the actual cargo
/// counts. Older saves without a source record fall back to their largest cargo.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BucketVisual {
    pub material: MaterialId,
    pub fill: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigPose {
    pub id: u32,
    pub kind: MachineKind,
    pub origin: Vec3,
    pub rotation: Quat,
    pub yaw: f32,
    pub radius_m: f32,
    pub depth_m: f32,
    pub working: bool,
    pub clock: u64,
    pub wheel_subtick: u16,
    pub bucket_fill: f32,
    pub bucket_visuals: [BucketVisual; EXCAVATOR_BUCKET_COUNT],
}

impl RigPose {
    /// A modulo-revolution phase, avoiding loss of low bits after long saves.
    pub fn wheel_phase(self) -> f32 {
        ((self.clock % WHEEL_TICKS) as f32 + self.wheel_subtick as f32 / WHEEL_SUBTICKS as f32) / WHEEL_TICKS as f32
    }

    /// The phase at which physical slot zero reaches the actual arm/chute
    /// direction for this pose. Slots are spaced by 1/16 revolution.
    pub fn wheel_discharge_phase(self) -> f32 {
        chute_subtick(self.radius_m, self.depth_m, self.kind.excavator_scale()) as f32 / REVOLUTION_SUBTICKS as f32
    }

    pub fn elapsed_s(self) -> f32 {
        (self.clock as f32 + self.wheel_subtick as f32 / WHEEL_SUBTICKS as f32)
            / vi_core::determinism::TICKS_PER_SECOND as f32
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
struct Excavation {
    // The local height band is in voxel units relative to the chassis.
    #[serde(default)]
    plan_geometry: u8,
    layer: Option<i32>,
    target: Option<IVec3>,
    cursor: u32,
    highest: Option<(i32, IVec3)>,
    had_target: bool,
    scan_pause: u8,
    // Remember a lateral obstacle until the combined motion clears it.
    // Otherwise an independent descent can undo the lift on the next tick.
    #[serde(default)]
    clearing_step: bool,
    #[serde(default)]
    unloading_clearance: bool,
    #[serde(default)]
    obstacle_clearance: bool,
    // Surface target may be removed by its leading tooth before the core
    // reaches the intended depth. Finish the local pass before retargeting.
    #[serde(default)]
    settle_target: bool,
    bucket: BTreeMap<MaterialId, u32>,
    /// Presentation only: source material before conversion to fracture output.
    #[serde(default)]
    bucket_visual_material: Option<MaterialId>,
    loads: VecDeque<BucketLoad>,
    wheel_subtick: u16,
    /// Old saves used eight logical sectors. The release time is converted to
    /// sixteen sectors once; neither the active nor queued material is discarded.
    #[serde(default)]
    physical_buckets: bool,
    /// Previous chute phase, in fixed wheel subticks. This lets a moving arm
    /// pass the chute across a filled scoop even when its wheel rotates slowly.
    #[serde(default)]
    previous_chute_subtick: Option<u32>,
}

#[derive(Clone, Serialize, Deserialize)]
struct BucketLoad {
    // Legacy absolute release sector, retained for loading older saves.
    release_sector: u64,
    items: BTreeMap<MaterialId, u32>,
    /// The physical scoop owning this cargo; independent of the moving chute.
    #[serde(default)]
    slot: Option<u8>,
    #[serde(default)]
    visual_material: Option<MaterialId>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Rig {
    pub(super) items: BTreeMap<MaterialId, u32>,
    // Commands expire each tick. A saved game never resumes with a key held.
    #[serde(skip)]
    pub(super) input: Option<RigControl>,
    pub(super) working: bool,
    clock: u64,
    yaw: f32,
    radius_m: f32,
    #[serde(default)]
    depth_m: f32,
    layer: u16,
    #[serde(default)]
    ring: u8,
    sweep: u16,
    travel: u32,
    scan: usize,
    #[serde(default)]
    move_cooldown: u8,
    #[serde(default)]
    excavation: Excavation,
    /// Presentation-only previous accepted pose. Never enters saves or hashes.
    #[serde(skip)]
    previous_excavator: Option<ExcavatorPresentation>,
}

impl Default for Rig {
    fn default() -> Self {
        Self {
            items: BTreeMap::new(),
            input: None,
            working: false,
            clock: 0,
            yaw: 0.0,
            radius_m: OUTER,
            depth_m: 0.0,
            layer: 0,
            ring: 0,
            sweep: 0,
            travel: 0,
            scan: 0,
            move_cooldown: 0,
            excavation: Excavation::default(),
            previous_excavator: None,
        }
    }
}

impl Rig {
    pub(super) fn new(kind: MachineKind) -> Self {
        Self { radius_m: OUTER * kind.excavator_scale(), ..Self::default() }
    }

    pub(super) fn restore_authored_geometry(&mut self, kind: MachineKind) {
        self.previous_excavator=None;
        if kind != MachineKind::Excavator { return; }
        let current_scale = kind.excavator_scale();
        let previous_scale = if self.radius_m < INNER * current_scale {
            0.2
        } else if self.radius_m > OUTER * current_scale {
            1.0
        } else {
            return;
        };
        let ratio = current_scale / previous_scale;
        self.radius_m = (self.radius_m * ratio).clamp(INNER * current_scale, OUTER * current_scale);
        self.depth_m *= ratio;
        self.layer = (f32::from(self.layer) * ratio).round() as u16;
        self.sweep = (self.sweep % 360) * (EXCAVATOR_SWEEP_STEPS / 360);
    }
}

impl MachineSystem {
    /// Rig command for the next simulation step. A neutral command holds manual mode.
    pub fn control_rig(&mut self, id: u32, input: RigControl) -> bool {
        let Some(m) = self
            .machines
            .iter_mut()
            .find(|m| m.id == id && m.build_ticks_left == 0)
        else {
            return false;
        };
        if !matches!(
            m.placement.kind,
            MachineKind::Excavator | MachineKind::MiniExcavator | MachineKind::TunnelDrill
        ) {
            return false;
        }
        let State::Rig(rig) = &mut m.state else {
            return false;
        };
        rig.input = Some(input);
        true
    }

    pub fn rig_pose(&self, id: u32) -> Option<RigPose> {
        self.machines.iter().find(|m| m.id == id)?.rig_pose()
    }

    pub fn rig_poses(&self) -> impl Iterator<Item = RigPose> + '_ {
        self.machines.iter().filter_map(Machine::rig_pose)
    }

    pub fn rig_at_ray(&self, eye: Vec3, look: Vec3, reach: f32) -> Option<u32> {
        let look = look.try_normalize()?;
        self.machines
            .iter()
            .filter(|m| {
                m.build_ticks_left == 0
                    && matches!(
                        m.placement.kind,
                        MachineKind::Excavator | MachineKind::MiniExcavator | MachineKind::TunnelDrill
                    )
            })
            .filter_map(|m| {
                Some((
                    m.id,
                    self.ray_box(eye, look, reach, self.bounds(&m.placement))?
                        .distance,
                ))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(id, _)| id)
    }
}

impl Machine {
    /// A collision query must not assemble the sixteen presentation-only cargo
    /// slots. Use the same authoritative pose and dimensions directly.
    pub(super) fn wheel_colliders(&self, voxel:f32) -> Option<[vi_core::OrientedCylinder;2]> {
        let State::Rig(r)=&self.state else { return None; };
        let p=self.placement;
        let scale=p.kind.excavator_scale();
        let rotation=p.rotation*Quat::from_rotation_y(r.yaw);
        let center=p.origin+rotation*Vec3::new(0.0,wheel_center_height(scale)-r.depth_m,-r.radius_m)/voxel;
        Some([(wheel_core_radius(scale),wheel_core_half_width(scale)),
              (wheel_hub_radius(scale),wheel_hub_half_width(scale))].map(|(radius,half_width)|vi_core::OrientedCylinder {
            center,axis:rotation*Vec3::X,radius:radius/voxel,half_height:half_width/voxel,
        }))
    }

    pub(super) fn rig_pose(&self) -> Option<RigPose> {
        let State::Rig(r) = &self.state else {
            return None;
        };
        let p = self.placement;
        Some(RigPose {
            id: self.id,
            kind: p.kind,
            origin: p.origin,
            rotation: p.rotation,
            yaw: r.yaw,
            radius_m: r.radius_m,
            depth_m: r.depth_m,
            working: r.working,
            clock: r.clock,
            wheel_subtick: r.excavation.wheel_subtick,
            bucket_fill: if p.kind.is_excavator() { (r.excavation.bucket.values().sum::<u32>() as f32 / bucket_capacity(p.kind.excavator_scale(), vi_core::units::WORLD_VOXEL_SIZE_M) as f32).clamp(0.0, 1.0) } else { 0.0 },
            bucket_visuals: if p.kind.is_excavator() { r.bucket_visuals(p.kind.excavator_scale()) } else { [BucketVisual::default(); EXCAVATOR_BUCKET_COUNT] },
        })
    }

    pub(super) fn interpolated_rig_pose(&self, alpha: f32) -> Option<RigPose> {
        let mut pose = self.rig_pose()?;
        let State::Rig(r) = &self.state else { return Some(pose) };
        if !pose.kind.is_excavator() { return Some(pose); }
        let Some(old) = r.previous_excavator else { return Some(pose) };
        let t = alpha.clamp(0.0, 1.0);
        if t>=1.0 {return Some(pose);}
        let delta = (pose.yaw - old.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
        pose.yaw = (old.yaw + delta*t).rem_euclid(std::f32::consts::TAU);
        pose.radius_m = old.radius_m + (pose.radius_m - old.radius_m)*t;
        pose.depth_m = old.depth_m + (pose.depth_m - old.depth_m)*t;
        let subticks = old.wheel_subticks + (((r.wheel_subticks()-old.wheel_subticks) as f32)*t).round() as i128;
        pose.clock = (subticks / WHEEL_SUBTICKS as i128) as u64;
        pose.wheel_subtick = (subticks % WHEEL_SUBTICKS as i128) as u16;
        Some(pose)
    }

    pub(super) fn advance_rig(
        &mut self,
        world: &mut VoxelWorld,
        occupied: &mut Arc<Occupancy>,
        voxel: f32,
        connected: bool,
        level: u32,
    ) {
        let State::Rig(r) = &mut self.state else {
            return;
        };
        let input = r.input.take();
        let p = self.placement;
        let x = Xform::new(&p, voxel);
        let budget = if p.kind.is_excavator() { 128 * level } else { (128 * level).min(r.room()) };
        let was_working = std::mem::take(&mut r.working);
        match p.kind {
            MachineKind::Excavator | MachineKind::MiniExcavator => {
                r.previous_excavator = Some(ExcavatorPresentation { yaw: r.yaw, radius_m: r.radius_m,
                    depth_m: r.depth_m, wheel_subticks: r.wheel_subticks() });
                r.excavate(world, occupied, x, input, budget, voxel, p.kind.excavator_scale())
            }
            MachineKind::Collector => r.collect(world, occupied, x, budget, voxel),
            MachineKind::TunnelDrill | MachineKind::Crusher => {
                let cmd = if p.kind == MachineKind::Crusher {
                    RigControl {
                        turn: 0,
                        drive: 1,
                        dig: true,
                        vertical: 0,
                    }
                } else {
                    input.unwrap_or_default()
                };
                let mut next = p;
                let mobile = !connected && cmd.drive != 0;
                if mobile {
                    next.origin -= p.rotation * Vec3::Z * cmd.drive.signum() as f32;
                }
                let cutting = cmd.dig && cmd.drive >= 0;
                let supported = p.kind == MachineKind::TunnelDrill
                    || (has_support(world, occupied, self.id, &p, voxel)
                        && (!mobile || has_support(world, occupied, self.id, &next, voxel)));
                if !(mobile || cutting) || !supported {
                    r.move_cooldown = 0;
                } else if r.move_cooldown > 0 {
                    r.move_cooldown -= 1;
                    r.working = was_working;
                } else {
                    let (clear, mined) = if cutting {
                        r.cut_face(
                            world,
                            occupied,
                            &next,
                            (128 * level) * u32::from(MOVE_INTERVAL),
                            voxel,
                        )
                    } else {
                        (true, false)
                    };
                    let moved = mobile
                        && (clear || cmd.drive <= 0)
                        && move_hull(world, occupied, self.id, p, next, voxel, &mut self.bricks);
                    if moved {
                        self.placement = next;
                        if p.kind == MachineKind::Crusher {
                            let interval = (4.0 / voxel).round().max(1.0) as u32;
                            r.travel = r.travel.wrapping_add(1) % interval;
                            if r.travel == 0 {
                                install_lamp(world, occupied, x);
                            }
                        }
                    }
                    r.working = moved || mined;
                    if r.working {
                        r.move_cooldown = MOVE_INTERVAL - 1;
                    }
                }
            }
            _ => unreachable!(),
        }
        if r.working && !p.kind.is_excavator() {
            r.clock = r.clock.wrapping_add(1);
        }
    }
}

/// Authoritative fixed-point discharge phase for scoop zero. The visible
/// wheel has its axle aligned to rig yaw, but the arm must be offset laterally
/// to place the wheel centre exactly on the commanded reach. Undo that yaw
/// correction to project the arm pivot into the wheel plane, then measure the
/// chute angle behind vertical. The same geometry is verified against the
/// actual sampled GLB transforms in the game model tests.
fn chute_subtick(radius_m: f32, depth_m: f32, scale: f32) -> u32 {
    let radius = (f64::from(radius_m) / f64::from(scale)).max(ARM_PIVOT_X);
    let sin_offset = ARM_PIVOT_X / radius;
    let cos_offset = (1.0 - sin_offset * sin_offset).max(0.0).sqrt();
    let aligned_pivot_z = ARM_PIVOT_X * sin_offset + ARM_PIVOT_Z * cos_offset;
    let behind = radius - aligned_pivot_z;
    let up = ARM_PIVOT_Y - (6.0 - f64::from(depth_m) / f64::from(scale));
    let angle = behind.atan2(up);
    let phase = 0.5 + 0.5 / BUCKETS as f64 + angle / std::f64::consts::TAU;
    (phase * REVOLUTION_SUBTICKS as f64).round() as u32
}

/// Continuous crossing of a periodic slot phase between two simulation ticks.
/// Relative phase can advance or retreat as the arm moves, including across
/// the revolution seam. Exact endpoints are counted on arrival, not again on
/// departure. A stationary scoop directly at the chute may still discharge.
fn crossed_chute(previous: i128, next: i128, slot: usize) -> bool {
    let slot_phase = slot as i128 * REVOLUTION_SUBTICKS / BUCKETS as i128;
    let a = previous - slot_phase;
    let b = next - slot_phase;
    if b > a {
        a.div_euclid(REVOLUTION_SUBTICKS) != b.div_euclid(REVOLUTION_SUBTICKS)
    } else if b < a {
        (a - 1).div_euclid(REVOLUTION_SUBTICKS) != (b - 1).div_euclid(REVOLUTION_SUBTICKS)
    } else {
        a.rem_euclid(REVOLUTION_SUBTICKS) == 0
    }
}

fn wheel_radius(scale: f32) -> f32 { EXCAVATOR_WHEEL_RADIUS_M * scale }
fn hardness_limit(scale: f32) -> f32 { if scale <= 0.25 { 2.0 } else { 5.0 } }
fn diggable(materials: &MaterialRegistry, id: MaterialId, scale: f32) -> bool {
    if id == AIR { return false; }
    let m = materials.get(id);
    m.state == MaterialState::Granular || (m.state == MaterialState::Solid
        && m.hardness <= hardness_limit(scale) && materials.is_granular(m.fracture_product))
}
fn bucket_capacity(scale: f32, voxel: f32) -> u32 {
    let outer = wheel_radius(scale);
    let inner = outer - EXCAVATOR_BUCKET_DEPTH_M * scale;
    (std::f32::consts::PI * (outer*outer-inner*inner) * (2.0*EXCAVATOR_CUTTER_HALF_M*scale)
        / BUCKETS as f32 / voxel.powi(3)).floor().max(1.0) as u32
}
// A pass is a complete scoop-depth slab, measured from its highest voxel.
// Set the centre so the solid core bottom contacts the slab top, not so
// only the outermost tooth barely touches the highest voxel.
fn layer_depth(layer: i32, voxel: f32, scale: f32) -> f32 {
    wheel_center_height(scale) - wheel_core_radius(scale) - (layer+1) as f32 * voxel
}
fn slab_layers(voxel: f32, scale: f32) -> i32 {
    // 1.6 m authored depth is exactly eight/four 0.1 m voxels at the current scales.
    // Absorb float representation noise at an integral slab boundary.
    (EXCAVATOR_BUCKET_DEPTH_M * scale / voxel + 1e-5).floor().max(1.0) as i32
}
fn slab_bottom(layer:i32, voxel:f32, scale:f32) -> i32 { layer - slab_layers(voxel,scale) + 1 }
pub(super) fn wheel_chord(scale:f32) -> f32 {
    (wheel_radius(scale).powi(2) - wheel_core_radius(scale).powi(2)).sqrt()
}
fn reachable_at_slab(p:Vec3, layer:i32, voxel:f32, scale:f32) -> bool {
    let depth=layer_depth(layer,voxel,scale).clamp(-EXCAVATOR_RAISE_M*scale, EXCAVATOR_DEPTH_M*scale-voxel);
    let radial=Vec2::new(p.x,p.z).length();
    let radial_offset=radial-radial.clamp(INNER*scale,OUTER*scale);
    let vertical=p.y-(wheel_center_height(scale)-depth);
    wheel_cut_contains(Vec3::new(0.0,vertical,radial_offset),scale)
}
fn eligible_layer(p: Vec3, voxel: f32, scale: f32) -> Option<i32> {
    let layer = (p.y / voxel).floor() as i32;
    let depth = layer_depth(layer, voxel, scale);
    if depth < -EXCAVATOR_RAISE_M * scale - voxel || depth > EXCAVATOR_DEPTH_M * scale - voxel + EXCAVATOR_BUCKET_DEPTH_M * scale { return None; }
    reachable_at_slab(p,layer,voxel,scale).then_some(layer)
}

impl Excavation {
    fn reset_plan(&mut self) {
        self.layer = None;
        self.target = None;
        self.cursor = 0;
        self.highest = None;
        self.had_target = false;
        self.scan_pause = 0;
        self.clearing_step = false;
        self.obstacle_clearance = false;
        self.settle_target = false;
    }

    /// Scan the work volume once to find the highest reachable voxel, then
    /// scan only that scoop-depth slab. Resume from a stable brick cursor, including
    /// after a save. Uniform air is skipped and exact reads are bounded by
    /// the geometric-brick budget, irrespective of GPU/streaming residency.
    fn locate(&mut self, world: &VoxelWorld, occupied: &Occupancy, x: Xform, voxel: f32, scale: f32) -> Option<IVec3> {
        if self.plan_geometry != EXCAVATION_PLAN_GEOMETRY { self.reset_plan(); self.plan_geometry = EXCAVATION_PLAN_GEOMETRY; }
        if let Some(cell) = self.target {
            if !occupied.contains_key(&cell) && diggable(world.materials(), world.get(cell), scale) { return Some(cell); }
            self.target = None;
            self.clearing_step = false;
            self.settle_target = false;
        }
        if self.scan_pause > 0 { self.scan_pause -= 1; return None; }
        let min_y = wheel_center_height(scale)-wheel_radius(scale)-(EXCAVATOR_DEPTH_M*scale-voxel);
        let max_y = wheel_center_height(scale)-wheel_core_radius(scale)+EXCAVATOR_RAISE_M*scale+voxel;
        let chord = wheel_chord(scale);
        let min_r = INNER * scale - chord;
        let max_r = OUTER * scale + chord;
        let (lo_y, hi_y) = self.layer.map_or((min_y, max_y), |l| (slab_bottom(l,voxel,scale) as f32 * voxel, (l+1) as f32 * voxel));
        let obb = x.obb(Vec3::new(-max_r, lo_y, -max_r), Vec3::new(max_r, hi_y, max_r));
        let half = obb.half_extents;
        let reach = (obb.rotation * Vec3::new(half.x,0.0,0.0)).abs()
                  + (obb.rotation * Vec3::new(0.0,half.y,0.0)).abs()
                  + (obb.rotation * Vec3::new(0.0,0.0,half.z)).abs();
        let lo = (obb.center - reach).floor().as_ivec3().div_euclid(IVec3::splat(8));
        let hi = (obb.center + reach).floor().as_ivec3().div_euclid(IVec3::splat(8));
        let span = hi-lo+IVec3::ONE;
        let up = x.rotation * Vec3::Y;
        let abs = up.abs();
        let major = if abs.x >= abs.y && abs.x >= abs.z { 0 } else if abs.y >= abs.z { 1 } else { 2 };
        let fast = (major+1)%3;
        let mid = (major+2)%3;
        let count = (span.x*span.y*span.z) as u32;
        let extent = 4.0 * 3.0_f32.sqrt() * voxel;
        let mut scanned = 0;
        let mut inspected = 0;
        while self.cursor < count && scanned < SCAN_BRICK_LIMIT && inspected < SCAN_REGION_BRICKS_PER_TICK {
            scanned += 1;
            let i = self.cursor as i32;
            let mut brick = lo;
            brick[fast] += i % span[fast];
            brick[mid] += (i/span[fast])%span[mid];
            let row = i/(span[fast]*span[mid]);
            brick[major] = if up[major] >= 0.0 { hi[major]-row } else { lo[major]+row };
            let base = brick*8;
            let q = x.to_local(base.as_vec3()+Vec3::splat(4.0));
            let radial = Vec2::new(q.x,q.z).length();
            // Skip bricks entirely outside the ring or height band and
            // below an already known maximum when looking for the top.
            if q.y+extent < lo_y || q.y-extent >= hi_y || radial+extent < min_r || radial-extent > max_r
                || (self.layer.is_none() && self.highest.is_some_and(|(l,_)| q.y+extent < l as f32*voxel)) {
                self.cursor += 1;
                continue;
            }
            // The work deadline counts geometrically eligible bricks even if
            // they happen to be uniform AIR. The same authoritative world may
            // be procedural on one peer and materialized on another.
            inspected += 1;
            let view = world.brick_view(base);
            if matches!(&view, vi_world::BrickView::Uniform(id) if !diggable(world.materials(), *id, scale)) {
                self.cursor += 1;
                continue;
            }
            let mut archived = [AIR; 512];
            let archive = matches!(&view, vi_world::BrickView::Unknown) && world.copy_archived_brick(base, &mut archived);
            for i in 0..512usize {
                // Dense/archived emptiness is already exact: reject empty
                // cells before radial transform and slab calculations. Unknown
                // generator reads stay behind the geometric predicate.
                let known = match &view {
                    vi_world::BrickView::Uniform(id) => Some(*id),
                    vi_world::BrickView::Dense(ids) => Some(ids[i]),
                    vi_world::BrickView::Unknown if archive => Some(archived[i]),
                    vi_world::BrickView::Unknown => None,
                };
                if known == Some(AIR) { continue; }
                let c = base + IVec3::new((i%8) as i32,(i/8%8) as i32,(i/64) as i32);
                let local=x.to_local(c.as_vec3()+Vec3::splat(0.5));
                let Some(layer) = eligible_layer(local,voxel,scale) else { continue };
                if self.layer.is_some_and(|l| layer>l || layer<slab_bottom(l,voxel,scale)) || self.highest.is_some_and(|(l,_)| l>layer) { continue; }
                if !matches!(&view, vi_world::BrickView::Uniform(_)) && !diggable(world.materials(),known.unwrap_or_else(||world.get(c)),scale) { continue; }
                if occupied.contains_key(&c) { continue; }
                if self.layer.is_some() {
                    // Revisit this brick after the target is cut, so none of
                    // its neighbouring cells on the same level is lost.
                    self.target=Some(c);
                    self.had_target=true;
                    return self.target;
                }
                if self.highest.is_none_or(|(l,_)| layer>l) { self.highest=Some((layer,c)); }
            }
            self.cursor += 1;
        }
        if self.cursor == count {
            self.cursor=0;
            if self.layer.is_none() {
                if let Some((layer,cell))=self.highest.take() {
                    self.layer=Some(layer);
                    self.target=Some(cell);
                    self.had_target=true;
                    return self.target;
                }
                self.scan_pause=30;
            } else if self.had_target {
                // A complete second pass must find no remaining resource;
                // material can fall into an already visited cell meanwhile.
                self.had_target=false;
            } else {
                self.reset_plan();
            }
        }
        None
    }
}

impl Rig {
    pub(super) fn room(&self) -> u32 {
        CAPACITY.saturating_sub(self.items.values().sum())
    }

    /// Add cargo after removing the source. When the cargo won't fit, retry the cell later.
    fn harvest(
        &mut self,
        world: &mut VoxelWorld,
        occupied: &Occupancy,
        cell: IVec3,
        loose_only: bool,
        ignore_hardness: bool,
        room: u32,
    ) -> Option<u32> {
        Self::harvest_into(&mut self.items, world, occupied, cell, loose_only, ignore_hardness, room)
    }

    fn harvest_into(
        items: &mut BTreeMap<MaterialId, u32>,
        world: &mut VoxelWorld,
        occupied: &Occupancy,
        cell: IVec3,
        loose_only: bool,
        ignore_hardness: bool,
        room: u32,
    ) -> Option<u32> {
        if occupied.contains_key(&cell) {
            return Some(0);
        }
        let id = world.get(cell);
        let Some((product, amount)) = Self::harvest_output(world.materials(), id, loose_only, ignore_hardness) else {
            return Some(0);
        };
        if amount > room || items.get(&product).copied().unwrap_or(0).checked_add(amount).is_none() {
            return None;
        }
        if !world.set(cell, AIR) {
            return Some(0);
        }
        *items.entry(product).or_default() += amount;
        Some(amount)
    }

    /// A source voxel is indivisible: compressed material may produce three
    /// loose units, so a nearly full scoop can lack room even before 100%.
    fn harvest_output(materials: &MaterialRegistry, id: MaterialId, loose_only: bool, ignore_hardness: bool) -> Option<(MaterialId, u32)> {
        let m = materials.get(id);
        match m.state {
            MaterialState::Granular => Some((id, 1)),
            MaterialState::Solid if !loose_only && (ignore_hardness || m.hardness <= DRILL_MAX_HARDNESS) => {
                let product = m.fracture_product;
                if !materials.is_granular(product) { return None; }
                let count = if materials.compressed_from(id) == Some(product) { 3 } else { 1 };
                let output_density = materials.get(product).density * count as f32;
                Some(if (m.density - output_density).abs() <= m.density * 1e-6 { (product, count) } else { (id, 1) })
            }
            _ => None,
        }
    }

    fn excavate(
        &mut self,
        world: &mut VoxelWorld,
        occupied: &Occupancy,
        x: Xform,
        input: Option<RigControl>,
        mut budget: u32,
        voxel: f32,
        scale: f32,
    ) {
        let (inner, outer) = (INNER * scale, OUTER * scale);
        let max_depth = EXCAVATOR_DEPTH_M * scale;
        let turn = EXCAVATOR_TURN_STEP;
        let previous = (self.yaw, self.radius_m, self.depth_m);
        let raise_limit = -EXCAVATOR_RAISE_M * scale;
        let mut horizontal = (previous.0, previous.1);
        let mut target_layer = None;
        let mut target_cell = None;
        let mut contact_hardness = 0.5_f32;
        let capacity = bucket_capacity(scale, voxel);
        let sector_rate = (u64::from(capacity)*BUCKETS).div_ceil(WHEEL_TICKS).max(1) as u32;
        budget = budget.min(sector_rate);
        let initial_budget = budget;
        let mut room = capacity.saturating_sub(self.excavation.bucket.values().sum());
        if self.excavation.loads.len() >= BUCKETS as usize || !self.active_bucket_available() { room = 0; }
        let full_at_start = room == 0;
        if room > 0 { self.excavation.unloading_clearance = false; }
        let spin = std::f32::consts::TAU * self.wheel_subticks().rem_euclid(REVOLUTION_SUBTICKS) as f32 / REVOLUTION_SUBTICKS as f32;
        // Preserve the local contact depth after the first surface voxel
        // crumbles. A solid slab is dug at full depth, not just shaved by
        // successively picking a new surface target one cell at a time.
        let settle = self.excavation.target.filter(|&cell| {
            if !self.excavation.settle_target || world.get(cell)!=AIR {return false;}
            let p=x.to_local(cell.as_vec3()+Vec3::splat(0.5));
            let layer=(p.y/voxel).floor() as i32;
            let depth=layer_depth(layer,voxel,scale).clamp(raise_limit,max_depth-voxel);
            self.depth_m < depth-1e-4
        });
        let unloading = input.is_none() && self.excavation.unloading_clearance;
        let clearing = input.is_none() && (unloading || self.excavation.obstacle_clearance);
        let requested = if clearing {
            (previous.0, previous.1, (previous.2 - 0.05).max(raise_limit))
        } else if let Some(cmd) = input {
            self.excavation.reset_plan();
            ((self.yaw + cmd.turn.signum() as f32 * turn).rem_euclid(std::f32::consts::TAU),
            (self.radius_m + cmd.drive.signum() as f32 * 0.05).clamp(inner, outer),
            (self.depth_m - cmd.vertical.signum() as f32 * 0.05).clamp(raise_limit, max_depth - voxel))
        } else if let Some(cell) = settle.or_else(||self.excavation.locate(world,occupied,x,voxel,scale)) {
            let p=x.to_local(cell.as_vec3()+Vec3::splat(0.5));
            let layer=self.excavation.layer.expect("target has a height band");
            target_layer=Some(layer);
            target_cell=Some(cell);
            // A slab controls the order of removal, not a rigid wheel height.
            // Its highest voxel may be meters away from this target. Lower
            // to the local target's surface, but never mine below the slab.
            let local_layer = (p.y / voxel).floor() as i32;
            let depth = layer_depth(local_layer, voxel, scale).clamp(raise_limit, max_depth - voxel);
            let radius=Vec2::new(p.x,p.z).length().clamp(inner,outer);
            let target=(-p.x).atan2(-p.z).rem_euclid(std::f32::consts::TAU);
            let delta=(target-self.yaw+std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)-std::f32::consts::PI;
            horizontal=(if delta.abs()>turn+1e-6 { (self.yaw+delta.signum()*turn).rem_euclid(std::f32::consts::TAU) } else { target },
                radius.clamp(previous.1-0.05,previous.1+0.05));
            // Move toward the selected high point while lifting/lowering at
            // the normal actuator rate; the terrain-only core still gates it.
            (horizontal.0,horizontal.1,depth.clamp(previous.2-0.05,previous.2+0.05))
        } else { previous };
        if input.is_none() && !clearing && target_layer.is_none() && self.excavation.bucket.is_empty() && self.excavation.loads.is_empty() { return; }
        let can_harvest = !clearing && (input.is_some() || target_layer.is_some());
        let half_width = EXCAVATOR_CUTTER_HALF_M * scale;
        let outer_radius = EXCAVATOR_WHEEL_RADIUS_M * scale;
        let core_radius = wheel_core_radius(scale);
        let core = Vec3::new(wheel_hub_half_width(scale), core_radius, core_radius);
        let inside = |v:Vec3| wheel_core_contains(v,scale);
        let frame = |pose: (f32, f32, f32)| {
            let mut transform = x;
            transform.rotation *= Quat::from_rotation_y(pose.0);
            let centre = Vec3::new(0.0, wheel_center_height(scale) - pose.2, -pose.1);
            (transform, centre)
        };
        let (old, old_centre) = frame(previous);
        // Only newly covered terrain cells block motion, so an embedded saved wheel
        // can back out. Machine ownership and voxelized hulls are deliberately not
        // physical obstacles for the cutter; harvest still protects both.
        let can_move = |pose, world: &VoxelWorld| {
            if pose == previous { return true; }
            let (next, centre) = frame(pose);
            !visit_wheel_terrain(world, &next.obb(centre - core, centre + core), |c| {
                let p = c.as_vec3() + Vec3::splat(0.5);
                (inside(next.to_local(p) - centre) && !inside(old.to_local(p) - old_centre)).then_some(())
            }, |_, _, ()| true)
        };
        let blocked = !can_move(requested,world);
        let mut chosen = if !blocked {
            self.excavation.clearing_step = false;
            requested
        } else if target_layer.is_some() && !clearing {
            // A combined turn/reach/descent can hit a lateral obstacle even
            // though the vertical path is clear. Try independent descent
            // before scraping the lip at the old, higher pose. If that path
            // is blocked too, slide or lift to follow the terrain. Each move
            // is bounded by the normal per-tick actuator rates.
            let raised = if previous.2 <= raise_limit { previous.2 } else { (previous.2 - 0.05).max(raise_limit) };
            let hold_height = (horizontal.0, horizontal.1, previous.2);
            let over_step = (horizontal.0, horizontal.1, raised);
            let lift = (previous.0, previous.1, raised);
            let lower_only = (previous.0, previous.1, requested.2);
            let mut chosen = previous;
            if !self.excavation.clearing_step && requested.2 > previous.2 && can_move(lower_only,world) {
                chosen = lower_only;
            }
            for candidate in [hold_height, over_step, lift] {
                if chosen != previous { break; }
                // A zero horizontal step can be a valid blocked descent at the
                // target; don't suppress a necessary lift when recovering a
                // deliberately lowered manual pose.
                let blocked_descent = horizontal == (previous.0, previous.1) && requested.2 > previous.2;
                if candidate == previous && !blocked_descent { continue; }
                if candidate != requested && can_move(candidate,world) {
                    chosen = candidate;
                    break;
                }
            }
            if chosen.2 < previous.2 { self.excavation.clearing_step = true; }
            chosen
        } else {
            previous
        };
        let terrain = |world: &VoxelWorld, cell: IVec3| {
            let m = world.get(cell);
            m != AIR && !world.materials().is_machine(m) && !occupied.contains_key(&cell)
        };
        let movement_contacts = |candidate: (f32,f32,f32), world: &VoxelWorld| -> Vec<IVec3> {
            if candidate == previous { return Vec::new(); }
            let (next, centre) = frame(candidate);
            let dyaw = (candidate.0-previous.0+std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)-std::f32::consts::PI;
            let (mid, mid_centre) = frame((previous.0 + dyaw*0.5, (previous.1+candidate.1)*0.5, (previous.2+candidate.2)*0.5));
            // Evaluate midpoint and destination, with a conservative bound for
            // the <0.15 m actuator step. Existing overlaps do not block escape.
            let extent=Vec3::new(half_width,outer_radius,outer_radius)+Vec3::splat(0.15);
            let mut contacts = Vec::new();
            visit_wheel_terrain(world, &next.obb(centre-extent,centre+extent), |cell| {
                let point=cell.as_vec3()+Vec3::splat(0.5);
                let b=next.to_local(point)-centre;
                let m=mid.to_local(point)-mid_centre;
                (wheel_cut_contains(b,scale) || wheel_cut_contains(m,scale)).then_some((point,b,m))
            }, |cell, _, (point,b,m)| {
                if occupied.contains_key(&cell) { return false; }
                let a=old.to_local(point)-old_centre;
                // A saved/settling wheel can start with terrain inside its
                // overall rim envelope. Permit retreat away from that cell,
                // but not deeper penetration or entry into a new cell. This
                // is required to raise over lower-band terrain without mining it.
                let radial=|p:Vec3|p.y*p.y+p.z*p.z;
                let leaving = (radial(b)>radial(a)+1e-5 && radial(m)>=radial(a)-1e-5)
                    || (b.x.abs()>a.x.abs()+1e-5 && m.x.abs()>=a.x.abs()-1e-5);
                if wheel_cut_contains(a,scale) && leaving { return false; }
                if tooth_sweep_contains(b,scale,spin,0.0) || tooth_sweep_contains(m,scale,spin,0.0) { contacts.push(cell); }
                false
            });
            contacts.sort_unstable_by_key(|&cell| contact_key(cell));
            contacts
        };
        let eligible = |world: &VoxelWorld, cell: IVec3| {
            if !can_harvest || !diggable(world.materials(),world.get(cell),scale) { return false; }
            let height=(x.to_local(cell.as_vec3()+Vec3::splat(0.5)).y/voxel).floor() as i32;
            target_layer.is_none_or(|layer| height<=layer && height>=slab_bottom(layer,voxel,scale))
        };
        // Clear only actual prospective tooth contact before the actuator may
        // accept a new pose. The head never moves into a still-solid cell.
        let contacts = movement_contacts(chosen,world);
        let mut hard_block = false;
        for &cell in &contacts {
            let mat=world.get(cell);
            let hardness=world.materials().get(mat).hardness.max(0.5);
            contact_hardness=contact_hardness.max(hardness);
            if eligible(world,cell) {
                self.cut_contact(world,occupied,cell,mat,hardness,&mut budget,&mut room);
            } else { hard_block = true; }
        }
        let motion_blocked = contacts.iter().any(|&cell|terrain(world,cell));
        if motion_blocked {
            chosen = previous;
            if input.is_none() && (hard_block || room==0) {
                let lift=(previous.0,previous.1,(previous.2-0.05).max(raise_limit));
                // Lift away from the contact, not into another tooth or core.
                if can_move(lift,world) && movement_contacts(lift,world).is_empty() { chosen=lift; }
                if room==0 { self.excavation.unloading_clearance=true; }
                if hard_block { self.excavation.obstacle_clearance=true; }
                if chosen!=previous { self.excavation.clearing_step=true; }
            }
        }
        (self.yaw,self.radius_m,self.depth_m)=chosen;
        let moving=chosen!=previous;
        let (wheel,centre)=frame(chosen);
        self.working |= moving || input.is_some() || target_layer.is_some() || clearing;
        let can_cut_in_place = input.is_some() || blocked || motion_blocked || target_cell.is_some_and(|cell| {
            wheel_cut_contains(wheel.to_local(cell.as_vec3()+Vec3::splat(0.5))-centre,scale)
        });
        // Query all contacts for the maximum free step before spending any
        // remaining excavation budget. Mixed materials cannot hide behind an
        // earlier cheap cell, and unmineable terrain is still an obstacle.
        let extent=Vec3::new(half_width,outer_radius,outer_radius);
        let mut contacts = Vec::new();
        visit_wheel_terrain(world, &wheel.obb(centre-extent,centre+extent), |cell| {
            let local=wheel.to_local(cell.as_vec3()+Vec3::splat(0.5))-centre;
            wheel_cut_contains(local,scale).then_some(local)
        }, |cell, mat, local| {
            if !occupied.contains_key(&cell) && tooth_sweep_contains(local,scale,spin,wheel_step_angle(WHEEL_SUBTICKS)) {
                contacts.push((cell,local));
                contact_hardness=contact_hardness.max(world.materials().get(mat).hardness.max(0.5));
            }
            false
        });
        contacts.sort_unstable_by_key(|&(cell,_)| contact_key(cell));
        // With no available scoop there is no cutting load: its tooth
        // collision must not freeze the angular phase that carries it to the
        // next slot/chute. A scoop that fills this tick retains the resisted
        // rate already measured for the cutting work it performed.
        let rate=if full_at_start { WHEEL_SUBTICKS } else { resisted_wheel_rate(contact_hardness) };
        let advance=wheel_step_angle(rate);
        let mut rotation_blocked=false;
        let mut non_capacity_blocked=false;
        for (cell,local) in contacts {
            if !tooth_sweep_contains(local,scale,spin,advance) || !terrain(world,cell) { continue; }
            let mat=world.get(cell);
            let hardness=world.materials().get(mat).hardness.max(0.5);
            let capacity_limited = if eligible(world,cell) && can_cut_in_place {
                self.cut_contact(world,occupied,cell,mat,hardness,&mut budget,&mut room)
            } else {
                if !eligible(world,cell) && (can_cut_in_place || !diggable(world.materials(),mat,scale)) { hard_block=true; }
                false
            };
            let remaining=terrain(world,cell);
            rotation_blocked |= remaining;
            non_capacity_blocked |= remaining && !capacity_limited;
        }
        if input.is_none() {
            if rotation_blocked && room==0 { self.excavation.unloading_clearance=true; }
            if !clearing && rotation_blocked && hard_block { self.excavation.obstacle_clearance=true; }
            if clearing && (!rotation_blocked || chosen.2 <= raise_limit+1e-4 || !moving) {
                self.excavation.obstacle_clearance=false;
                if rotation_blocked && chosen.2 <= raise_limit+1e-4 { self.excavation.unloading_clearance=false; }
            }
        }
        // If a non-cuttable obstacle blocks the wheel even while stationary,
        // retreat next tick and resume the slab scan at another target.
        if input.is_none() && target_layer.is_some() && !moving && budget==initial_budget
            && (hard_block || blocked || motion_blocked) && !self.excavation.unloading_clearance && !self.excavation.obstacle_clearance {
            self.excavation.target=None;
            self.excavation.clearing_step=false;
            self.excavation.settle_target=false;
            self.excavation.cursor=self.excavation.cursor.saturating_add(1);
            self.excavation.had_target=true;
        }
        // Rotation with full cargo is a non-cutting transfer step, even if a
        // tooth overlaps terrain. A nearly full scoop unable to fit any of
        // its remaining eligible source voxels may also leave the loading
        // sector; real obstacles and budget-limited partial cutting still
        // stop rotation. Arm/core movement remains independently blocked.
        // A stopped rotation still processes changes to the chute pose.
        let capacity_clearance = room == 0 || !non_capacity_blocked;
        self.advance_wheel_by(if rotation_blocked && !capacity_clearance {0}else{rate},self.working,scale);
    }

    /// Returns true only if an intact source cannot fit in the active scoop,
    /// not because the tick's work budget is exhausted or terrain is blocked.
    fn cut_contact(&mut self, world:&mut VoxelWorld, occupied:&Occupancy, cell:IVec3, mat:MaterialId,
        hardness:f32, budget:&mut u32, room:&mut u32) -> bool {
        let cost=(hardness*2.0).ceil() as u32;
        let available=(*budget/cost).min(*room);
        if *room==0 {return true;}
        if available>0 {
            if let Some(mined)=Self::harvest_into(&mut self.excavation.bucket,world,occupied,cell,false,true,available) {
                *budget-=mined*cost;
                *room-=mined;
                if mined>0 {
                    self.excavation.bucket_visual_material=Some(mat); self.working=true;
                    if self.excavation.target == Some(cell) { self.excavation.settle_target=true; }
                }
                return false;
            }
        }
        Self::harvest_output(world.materials(),mat,false,true).is_some_and(|(_,amount)|amount>*room)
    }

    fn wheel_subticks(&self) -> i128 {
        self.clock as i128 * WHEEL_SUBTICKS as i128 + self.excavation.wheel_subtick as i128
    }

    fn bucket_sector(&self) -> u64 {
        (self.wheel_subticks() * BUCKETS as i128 / REVOLUTION_SUBTICKS) as u64
    }

    fn legacy_loaded_slot(release_sector: u64, physical_buckets: bool) -> usize {
        let release_sector = if physical_buckets { release_sector } else { release_sector.saturating_mul(2) };
        ((release_sector % BUCKETS + BUCKETS - (LEGACY_DISCHARGE_SECTORS + 1)) % BUCKETS) as usize
    }

    fn loaded_slot(&self, load: &BucketLoad) -> usize {
        load.slot.filter(|&slot| (slot as usize) < EXCAVATOR_BUCKET_COUNT).map_or_else(
            || Self::legacy_loaded_slot(load.release_sector, self.excavation.physical_buckets), usize::from)
    }

    fn active_bucket_available(&self) -> bool {
        let slot = (self.bucket_sector() % BUCKETS) as usize;
        !self.excavation.loads.iter().any(|load| self.loaded_slot(load) == slot)
    }

    fn bucket_visuals(&self, scale: f32) -> [BucketVisual; EXCAVATOR_BUCKET_COUNT] {
        let capacity = bucket_capacity(scale, vi_core::units::WORLD_VOXEL_SIZE_M) as f32;
        let mut visuals = [BucketVisual::default(); EXCAVATOR_BUCKET_COUNT];
        let mut largest = [0; EXCAVATOR_BUCKET_COUNT];
        let mut explicit = [false; EXCAVATOR_BUCKET_COUNT];
        let mut add = |slot: usize, items: &BTreeMap<MaterialId, u32>, source: Option<MaterialId>| {
            if items.values().all(|&count| count == 0) { return; }
            let vis = &mut visuals[slot];
            // Legacy saves may lack the source tag. Pick a stable real product
            // only until a source tag exists; never override a known source by
            // selecting the dominant material or an unmined terrain sample.
            for (&material, &count) in items {
                if count == 0 { continue; }
                vis.fill = (vis.fill + count as f32 / capacity).min(1.0);
                if !explicit[slot] && (count > largest[slot] || (count == largest[slot] && material < vis.material)) {
                    largest[slot] = count;
                    vis.material = material;
                }
            }
            if let Some(material) = source.filter(|&material| material != AIR) {
                explicit[slot] = true;
                vis.material = material;
            }
        };
        for load in &self.excavation.loads {
            add(self.loaded_slot(load), &load.items, load.visual_material);
        }
        add((self.bucket_sector() % BUCKETS) as usize, &self.excavation.bucket, self.excavation.bucket_visual_material);
        visuals
    }

    #[cfg(test)]
    fn advance_wheel(&mut self, hardness: f32, active: bool, scale: f32) {
        self.advance_wheel_by(resisted_wheel_rate(hardness), active, scale);
    }

    fn advance_wheel_by(&mut self, rate: u32, active: bool, scale: f32) {
        if !active && self.excavation.bucket.is_empty() && self.excavation.loads.is_empty() { return; }
        let physical_buckets = self.excavation.physical_buckets;
        // Convert both historical queue formats before changing the flag. Keep
        // the contents with the slot they were already drawn in, never infer a
        // different slot from the current arm's release angle.
        for load in &mut self.excavation.loads {
            if load.slot.is_none() {
                load.slot = Some(Self::legacy_loaded_slot(load.release_sector, physical_buckets) as u8);
            }
        }
        self.excavation.physical_buckets = true;
        let chute = chute_subtick(self.radius_m, self.depth_m, scale);
        let prior_chute = self.excavation.previous_chute_subtick.replace(chute).unwrap_or(chute);
        let before = self.wheel_subticks() - i128::from(prior_chute);
        self.working=true;
        let prior=self.bucket_sector();
        let advance=self.excavation.wheel_subtick as u32+rate;
        self.clock=self.clock.wrapping_add(u64::from(advance/WHEEL_SUBTICKS));
        self.excavation.wheel_subtick=(advance%WHEEL_SUBTICKS) as u16;
        let now=self.bucket_sector();
        let after = self.wheel_subticks() - i128::from(chute);
        if now != prior && !self.excavation.bucket.is_empty() {
            // Exactly one physical scoop leaves the active loading sector.
            self.excavation.loads.push_back(BucketLoad { release_sector: now + LEGACY_DISCHARGE_SECTORS,
                items: std::mem::take(&mut self.excavation.bucket), slot: Some((prior % BUCKETS) as u8),
                visual_material: self.excavation.bucket_visual_material.take() });
        }
        // Release only when the centre of a loaded scoop crosses the actual
        // chute direction. The arm may move it across a scoop forwards or
        // backwards during a tick. If the output is full, the remainder rides
        // that same scoop until a subsequent crossing.
        let pending = self.excavation.loads.len();
        for _ in 0..pending {
            let mut load = self.excavation.loads.pop_front().unwrap();
            if crossed_chute(before, after, self.loaded_slot(&load)) {
                for (&mat,count) in &mut load.items {
                    let output=self.items.entry(mat).or_default();
                    let moved=(*count).min(u32::MAX-*output);
                    *count-=moved; *output+=moved;
                }
                load.items.retain(|_,count|*count!=0);
            }
            if !load.items.is_empty() { self.excavation.loads.push_back(load); }
        }
    }

    pub(super) fn bucket_cargo(&self) -> impl Iterator<Item=(&MaterialId,&u32)> {
        self.excavation.bucket.iter().chain(self.excavation.loads.iter().flat_map(|load|load.items.iter()))
    }
    pub(super) fn has_cargo(&self) -> bool {
        !self.items.is_empty() || self.bucket_cargo().any(|(_,count)|*count!=0)
    }

    fn collect(
        &mut self,
        world: &mut VoxelWorld,
        occupied: &Occupancy,
        x: Xform,
        mut budget: u32,
        voxel: f32,
    ) {
        if budget == 0 {
            return;
        }
        let materials = world.materials().clone();
        let caught = world.catch_grains_matching(budget as usize, |p, material| {
            let p = x.to_local(p);
            materials.is_granular(material)
                && (5.2..=7.6).contains(&p.y)
                && p.x.abs().max(p.z.abs()) <= 3.3
        });
        for (_, material) in caught {
            *self.items.entry(material).or_default() += 1;
            budget -= 1;
            self.working = true;
        }
        let width = (6.6 / voxel).ceil() as usize;
        let height = (1.6 / voxel).ceil() as usize;
        // A rotating window bounds the work even on an empty funnel.
        for _ in 0..256 {
            if budget == 0 {
                break;
            }
            let i = self.scan;
            self.scan = (i + 1) % (width * width * height);
            let local = Vec3::new(
                (i % width) as f32,
                (i / (width * width)) as f32,
                ((i / width) % width) as f32,
            );
            let c = x
                .to_world((local + Vec3::splat(0.5)) * voxel + Vec3::new(-3.3, 6.0, -3.3))
                .floor()
                .as_ivec3();
            if self.harvest(world, occupied, c, true, false, budget) == Some(1) {
                self.working = true;
                budget -= 1;
            }
        }
    }

    fn cut_face(
        &mut self,
        world: &mut VoxelWorld,
        occupied: &Occupancy,
        p: &Placement,
        budget: u32,
        voxel: f32,
    ) -> (bool, bool) {
        let limit = self.room().min(budget);
        let mut left = limit;
        let x = Xform::new(p, voxel);
        let (lo, hi) = MachineSystem::column(p);
        let min = Vec3::new(lo.x - 0.2, 0.0, lo.z - voxel * 0.5);
        let clearance = if p.kind == MachineKind::Crusher { 5.4 } else { 0.0 };
        let max = Vec3::new(hi.x + 0.2, (hi.y + 0.2).max(clearance), lo.z + voxel * 1.5);
        let mut clear = true;
        for c in obb_cells(&x.obb(min, max)) {
            if world.get(c) == AIR {
                continue;
            }
            let mined = self.harvest(world, occupied, c, false, false, left).unwrap_or(0);
            clear &= mined != 0;
            left -= mined;
        }
        (clear, left < limit)
    }
}

/// Cells swept into one box but not the other. Straight motion exposes a single
/// thin slice, so the common case is proportional to the cross-section, not length.
fn difference(a: Placement, b: Placement, voxel: f32) -> Vec<IVec3> {
    let (mut lo, mut hi) = MachineSystem::column(&a);
    let x = Xform::new(&a, voxel);
    let y = Xform::new(&b, voxel);
    let other = y.obb(lo, hi);
    if a.rotation == b.rotation {
        if x.to_local(b.origin).z > 0.0 {
            hi.z = lo.z + voxel * 1.5;
        } else {
            lo.z = hi.z - voxel * 1.5;
        }
    }
    let inv = other.rotation.inverse();
    obb_cells(&x.obb(lo, hi))
        .into_iter()
        .filter(|cell| {
            let local = inv * (cell.as_vec3() + Vec3::splat(0.5) - other.center);
            local
                .abs()
                .cmpgt(other.half_extents + Vec3::splat(SEAM_TOLERANCE))
                .any()
        })
        .collect()
}

/// Sample under both ends of the chassis. The hull itself cannot count as a floor.
fn has_support(
    world: &VoxelWorld,
    occupied: &Occupancy,
    id: u32,
    p: &Placement,
    voxel: f32,
) -> bool {
    let (lo, hi) = MachineSystem::column(p);
    let x = Xform::new(p, voxel);
    [lo.z + voxel * 0.5, hi.z - voxel * 0.5]
        .into_iter()
        .all(|z| {
            [lo.x * 0.7, 0.0, hi.x * 0.7].into_iter().any(|side| {
                [0.5, 1.5, 2.5].into_iter().any(|depth| {
                    let cell = x
                        .to_world(Vec3::new(side, -depth * voxel, z))
                        .floor()
                        .as_ivec3();
                    match occupied.get(&cell) {
                        Some(&owner) => owner != id,
                        None => world.get(cell) != AIR,
                    }
                })
            })
        })
}

fn move_hull(
    world: &VoxelWorld,
    occupancy: &mut Arc<Occupancy>,
    id: u32,
    old: Placement,
    next: Placement,
    voxel: f32,
    keys: &mut Arc<[IVec3]>,
) -> bool {
    let entering = difference(next, old, voxel);
    if entering
        .iter()
        .any(|c| !world.in_bounds(*c) || occupancy.contains_key(c) || world.get(*c) != AIR)
    {
        return false;
    }
    let owners = Arc::make_mut(occupancy);
    let mut next_keys = keys.to_vec();
    for cell in difference(old, next, voxel) {
        if owners.get(&cell) == Some(&id) {
            owners.remove(&cell);
        }
    }
    for cell in entering {
        owners.insert(cell, id);
        next_keys.push(Occupancy::address(cell).0);
    }
    next_keys.sort_unstable_by_key(|k| (k.x, k.y, k.z));
    next_keys.dedup();
    next_keys.retain(|&key| {
        owners.compact(key);
        match owners.bricks.get(&key) {
            Some(Owners::Uniform(owner)) => *owner == id,
            Some(Owners::Dense(ids)) => ids.contains(&id),
            None => false,
        }
    });
    *keys = next_keys.into();
    true
}

fn install_lamp(world: &mut VoxelWorld, occupied: &Occupancy, x: Xform) {
    let Some(light) = world.materials().id("light_cube_green") else {
        return;
    };
    // Inside the cleared roof, above the crusher chassis.
    for c in obb_cells(&x.obb(Vec3::new(-0.25, 5.1, -3.0), Vec3::new(0.25, 5.4, -2.5))) {
        if !occupied.contains_key(&c) && world.get(c) == AIR {
            world.set(c, light);
        }
    }
}
