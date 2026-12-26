//! Tick-driven equipment. Positions are in voxels, tool dimensions in local metres.
//! The digging face is -Z, leaving the +Z side free for unloading.
use super::*;

#[cfg(test)]
mod tests;

pub(super) const CAPACITY: u32 = 100_000;
pub const EXCAVATOR_OUTER_RADIUS_M: f32 = 39.0;
pub const EXCAVATOR_INNER_RADIUS_M: f32 = 23.75;
const OUTER: f32 = EXCAVATOR_OUTER_RADIUS_M;
const INNER: f32 = EXCAVATOR_INNER_RADIUS_M;
pub(super) const EXCAVATOR_DEPTH_M: f32 = 15.0;
pub(super) const EXCAVATOR_CUTTER_HALF_M: f32 = 2.128_893;
const EXCAVATOR_WHEEL_RADIUS_M: f32 = 6.807_535;
const EXCAVATOR_BUCKET_DEPTH_M: f32 = 0.75;
const EXCAVATOR_RAISE_M: f32 = 6.0;
const EXCAVATOR_SWEEP_STEPS: u16 = vi_core::determinism::TICKS_PER_SECOND as u16 * 60;
// One full revolution per simulated minute.
const EXCAVATOR_TURN_STEP: f32 = std::f32::consts::TAU / EXCAVATOR_SWEEP_STEPS as f32;
// At half a voxel above the tangent, the full-size wheel cuts a 1.16 m
// chord and the mini wheel cuts 0.82 m. Leave overlap on both paths.
const RING_STEP_M: f32 = 1.5;
const MOVE_INTERVAL: u8 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RigControl {
    pub turn: i8,
    pub drive: i8,
    pub dig: bool,
    #[serde(default)]
    pub vertical: i8,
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
        }
    }
}

impl Rig {
    pub(super) fn new(kind: MachineKind) -> Self {
        Self { radius_m: OUTER * kind.excavator_scale(), ..Self::default() }
    }

    pub(super) fn restore_authored_geometry(&mut self, kind: MachineKind) {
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
        })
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
        if r.working {
            r.clock = r.clock.wrapping_add(1);
        }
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
        if occupied.contains_key(&cell) {
            return Some(0);
        }
        let id = world.get(cell);
        let materials = world.materials();
        let m = materials.get(id);
        let (product, amount) = match m.state {
            MaterialState::Granular => (id, 1),
            MaterialState::Solid if !loose_only && (ignore_hardness || m.hardness <= DRILL_MAX_HARDNESS) => {
                let product = m.fracture_product;
                if !materials.is_granular(product) {
                    return Some(0);
                }
                let count = if materials.compressed_from(id) == Some(product) {
                    3
                } else {
                    1
                };
                let output_density = materials.get(product).density * count as f32;
                if (m.density - output_density).abs() <= m.density * 1e-6 {
                    (product, count)
                } else {
                    (id, 1)
                }
            }
            _ => return Some(0),
        };
        if amount > room || self.items.get(&product).copied().unwrap_or(0).checked_add(amount).is_none() {
            return None;
        }
        if !world.set(cell, AIR) {
            return Some(0);
        }
        *self.items.entry(product).or_default() += amount;
        Some(amount)
    }

    fn excavate(
        &mut self,
        world: &mut VoxelWorld,
        occupied: &Occupancy,
        mut x: Xform,
        input: Option<RigControl>,
        mut budget: u32,
        voxel: f32,
        scale: f32,
    ) {
        let (inner, outer) = (INNER * scale, OUTER * scale);
        let max_depth = EXCAVATOR_DEPTH_M * scale;
        let turn = EXCAVATOR_TURN_STEP;
        let previous = (self.yaw, self.radius_m, self.depth_m);
        let outward = self.layer % 2 == 1;
        let raise_limit = -EXCAVATOR_RAISE_M * scale;
        let mut automatic_goal = None;
        let mut horizontal = (previous.0, previous.1);
        let mut lifting = false;
        let requested = if let Some(cmd) = input {
            (
                (self.yaw + cmd.turn.signum() as f32 * turn).rem_euclid(std::f32::consts::TAU),
                (self.radius_m + cmd.drive.signum() as f32 * 0.05).clamp(inner, outer),
                (self.depth_m - cmd.vertical.signum() as f32 * 0.05).clamp(raise_limit, max_depth - voxel),
            )
        } else {
            let layer = f32::from(self.layer) * voxel;
            if layer >= max_depth || budget == 0 { return; }
            // Reference the lowest tooth to the surface, not the axle.
            let depth = (5.94 - EXCAVATOR_WHEEL_RADIUS_M) * scale + layer + voxel;
            let offset = f32::from(self.ring) * RING_STEP_M * scale;
            let radius = if outward { (inner + offset).min(outer) } else { (outer - offset).max(inner) };
            let target = f32::from(self.sweep) * turn;
            let delta = (target - self.yaw + std::f32::consts::PI)
                .rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            horizontal = (
                if delta.abs() > turn + 1e-6 {
                    (self.yaw + delta.signum() * turn).rem_euclid(std::f32::consts::TAU)
                } else { target },
                radius.clamp(self.radius_m - 0.05, self.radius_m + 0.05),
            );
            automatic_goal = Some((target, radius, depth));
            lifting = self.depth_m > depth;
            if lifting {
                // Recover a deeper manual pose before resuming the planned cut.
                (previous.0, previous.1, (self.depth_m - 0.05).max(depth))
            } else {
                (horizontal.0, horizontal.1, (self.depth_m + 0.05).min(depth))
            }
        };
        let half_width = EXCAVATOR_CUTTER_HALF_M * scale;
        let outer_radius = EXCAVATOR_WHEEL_RADIUS_M * scale;
        let inner_radius = (outer_radius - EXCAVATOR_BUCKET_DEPTH_M * scale).max(0.0);
        let core = Vec3::new(half_width, inner_radius, inner_radius);
        let inside = |v: Vec3| v.x.abs() <= half_width && v.y * v.y + v.z * v.z < inner_radius * inner_radius;
        let frame = |pose: (f32, f32, f32)| {
            let mut transform = x;
            transform.rotation *= Quat::from_rotation_y(pose.0);
            let centre = Vec3::new(0.0, 5.94 * scale - pose.2, -pose.1);
            (transform, centre)
        };
        let (old, old_centre) = frame(previous);
        // Only newly covered terrain cells block motion, so an embedded saved wheel
        // can back out. Machine ownership and voxelized hulls are deliberately not
        // physical obstacles for the cutter; harvest still protects both.
        let can_move = |pose| {
            if pose == previous { return true; }
            let (next, centre) = frame(pose);
            !iter_obb_cells(&next.obb(centre - core, centre + core)).any(|c| {
                let p = c.as_vec3() + Vec3::splat(0.5);
                if !inside(next.to_local(p) - centre) || inside(old.to_local(p) - old_centre) {
                    return false;
                }
                let material = world.get(c);
                material != AIR && !world.materials().is_machine(material)
            })
        };
        let blocked = !can_move(requested);
        let mut contour = false;
        let chosen = if !blocked {
            requested
        } else if automatic_goal.is_some() {
            // Follow the surface rather than reverting all three axes and
            // freezing. First slide horizontally without lowering, then try
            // lifting while moving, and finally lift in place to clear a step.
            // Each candidate is bounded by the normal per-tick actuator rates.
            let raised = if previous.2 <= raise_limit { previous.2 } else { (previous.2 - 0.05).max(raise_limit) };
            let hold_height = (horizontal.0, horizontal.1, previous.2);
            let over_step = (horizontal.0, horizontal.1, raised);
            let lift = (previous.0, previous.1, raised);
            let mut chosen = previous;
            for candidate in [hold_height, over_step, lift] {
                // A zero horizontal step can be a valid blocked descent at the
                // target; don't suppress a necessary lift when recovering a
                // deliberately lowered manual pose.
                let blocked_descent = horizontal == (previous.0, previous.1) && requested.2 > previous.2;
                if candidate == previous && !blocked_descent { continue; }
                if candidate != requested && can_move(candidate) {
                    chosen = candidate;
                    contour = candidate.0 == horizontal.0 && candidate.1 == horizontal.1;
                    break;
                }
            }
            chosen
        } else {
            previous
        };
        (self.yaw, self.radius_m, self.depth_m) = chosen;
        let moving = chosen != previous;
        let aligned = automatic_goal.is_some_and(|(yaw, radius, depth)| {
            self.yaw == yaw && self.radius_m == radius
                && (self.depth_m == depth || (contour && self.depth_m <= depth))
        });
        let (wheel, centre) = frame(chosen);
        x = wheel;
        self.working = moving || input.is_none();
        if budget == 0 || (lifting && !aligned && !blocked) { return; }
        let initial_budget = budget;
        // A collision is not a reason to stop the rotating teeth: they can
        // clear the rim at the actual safe pose, then the next tick retries.
        let lo = centre - Vec3::new(half_width, outer_radius, outer_radius);
        let hi = centre + Vec3::new(half_width, outer_radius, outer_radius);
        for c in iter_obb_cells(&x.obb(lo, hi)) {
            let local = x.to_local(c.as_vec3() + Vec3::splat(0.5)) - centre;
            let radius_sq = local.y * local.y + local.z * local.z;
            if local.x.abs() > half_width || radius_sq < inner_radius * inner_radius || radius_sq > outer_radius * outer_radius {
                continue;
            }
            let Some(mined) = self.harvest(world, occupied, c, false, true, budget) else {
                continue;
            };
            budget -= mined;
            if mined > 0 { self.working = true; }
            if budget == 0 { return; }
        }
        let Some((_, target_radius, _)) = automatic_goal else { return; };
        // An immovable waypoint beyond the actuator's reach must not trap the
        // entire automatic schedule. Retry while the rim can still cut;
        // otherwise advance the requested angle without teleporting the wheel.
        let unreachable = blocked && !moving && budget == initial_budget;
        if !aligned && !unreachable { return; }
        self.sweep += 1;
        if self.sweep == EXCAVATOR_SWEEP_STEPS {
            self.sweep = 0;
            if (outward && target_radius >= outer) || (!outward && target_radius <= inner) {
                self.layer += 1;
                self.ring = 0;
            } else {
                self.ring += 1;
            }
        }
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
