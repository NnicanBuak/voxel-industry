//! Local fracture of solid rock by impacts: cracks along face bonds, detached chunks and sand.
//!
//! A strike crushes the rock right under the tool into loose grains, and spends the rest of its
//! energy breaking bonds along a noisy bowl-shaped crack around the impact (conchoidal
//! fracture) and along a few radial cracks inside it. Rock that loses every bond to the massif
//! becomes rigid [`vi_world::Fragment`]s. Only cells near the impact are scanned, and the
//! connectivity search gives up (counts the piece as anchored) after a fixed number of cells.
//!
//! The pickaxe's target balance, half the broken mass as chunks and half as sand, is held
//! across strikes through [`vi_world::FractureLedger`]: crack faces of a detached chunk are
//! ground into sand only as far as the running balance needs. No step creates mass: a voxel
//! leaves the massif either in a fragment or as one loose voxel.

use std::collections::{HashMap, HashSet, VecDeque};

use glam::{IVec3, Quat, Vec3};
use vi_core::noise::{perlin3, rand3};
use vi_core::{MaterialState, AIR};
use vi_world::fracture::bond_key;
use vi_world::{FragmentShape, VoxelWorld, BOND_AXES, MAX_FRAGMENT_EXTENT};

/// Face directions in a fixed order.
pub const FACES: [IVec3; 6] = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];
/// Pieces smaller than this are ground into sand instead of becoming bodies, voxels.
pub const MIN_FRAGMENT_VOXELS: usize = 8;
/// Largest rock volume one strike can affect, voxels; bounds the scanned region.
pub const MAX_STRIKE_VOXELS: f32 = 3000.0;
/// Most of a detached chunk ground into sand to keep the balance, share of its mass.
const MAX_CRACK_SAND_SHARE: f64 = 0.6;
/// Target share of the broken rock mass that leaves as chunks.
pub const TARGET_SOLID_SHARE: f64 = 0.5;
/// Bowl depth relative to its width: chips are flatter than half-spheres.
const BOWL_DEPTH: f32 = 0.75;

/// One blow of a fracturing tool, world voxels.
#[derive(Clone, Copy, Debug)]
pub struct ImpactEvent {
    /// Solid voxel that was hit.
    pub cell: IVec3,
    /// Contact point.
    pub point: Vec3,
    /// Unit direction of the blow, into the rock.
    pub direction: Vec3,
    /// Work units (hardness · voxels) the blow can spend.
    pub energy: f32,
    /// Radius of the tool head, voxels; lower bound of the crushed spot.
    pub radius: f32,
    /// Tool that struck; mixed into the crack noise so tools leave different patterns.
    pub tool: u8,
    /// Deterministic per-blow seed (tick or blow counter).
    pub seed: u32,
    /// Hardest rock the tool can break.
    pub max_hardness: f32,
    /// Launch speed of the loose grains, m/s.
    pub chip_speed_m_s: f32,
}

/// Caps on the work of one strike.
#[derive(Clone, Copy, Debug)]
pub struct StrikeBudget {
    /// Connectivity search: a piece still growing past this many cells is anchored.
    pub max_component: usize,
    /// Individual grains launched per strike; the rest leave as sand balls.
    pub max_grains: usize,
}

impl Default for StrikeBudget {
    fn default() -> Self {
        Self { max_component: 2048, max_grains: 256 }
    }
}

/// What a strike did.
#[derive(Clone, Debug, Default)]
pub struct StrikeOutcome {
    /// Solid voxels crushed into sand right under the tool.
    pub crushed: u32,
    /// Voxels ground into sand on crack faces and from tiny pieces.
    pub crack_sand: u32,
    /// Ids of the new rigid fragments.
    pub fragments: Vec<u64>,
    /// Source rock mass that became fragments and sand, kg.
    pub fragment_kg: f64,
    pub sand_kg: f64,
    pub bonds_broken: u32,
    pub bonds_damaged: u32,
    /// Cells visited by the connectivity search.
    pub searched: usize,
    /// Rock in reach was too hard for the tool.
    pub too_hard: bool,
}

impl StrikeOutcome {
    /// Solid voxels that left the massif.
    pub fn broken(&self) -> u32 {
        self.crushed + self.crack_sand
    }
}

fn smooth_noise(p: Vec3, seed: u32) -> f32 {
    perlin3(p, seed).clamp(-1.0, 1.0)
}

fn is_solid(world: &VoxelWorld, p: IVec3) -> bool {
    world.materials().get(world.get(p)).state == MaterialState::Solid
}

/// Whether solid neighbours `a` and `b` are still bonded.
fn bonded(world: &VoxelWorld, a: IVec3, b: IVec3) -> bool {
    !world.cracks().is_broken_between(a, b)
}

/// Grows the piece containing `seed` through intact bonds. `None` when it reaches
/// `max_cells` cells or outgrows a fragment's grid: then it is part of the massif.
pub fn detached_component(world: &VoxelWorld, seed: IVec3, max_cells: usize, visited: &mut usize) -> Option<Vec<IVec3>> {
    if !is_solid(world, seed) { return None; }
    let mut seen = HashSet::from([seed]);
    let mut queue = VecDeque::from([seed]);
    let mut cells = Vec::new();
    let (mut lo, mut hi) = (seed, seed);
    while let Some(c) = queue.pop_front() {
        cells.push(c);
        *visited += 1;
        lo = lo.min(c);
        hi = hi.max(c);
        if cells.len() > max_cells || (hi - lo).max_element() >= MAX_FRAGMENT_EXTENT {
            return None;
        }
        for d in FACES {
            let n = c + d;
            if !seen.contains(&n) && is_solid(world, n) && bonded(world, c, n) {
                seen.insert(n);
                queue.push_back(n);
            }
        }
    }
    cells.sort_by_key(|c| (c.z, c.y, c.x));
    Some(cells)
}

/// Crack geometry of one strike around `center`.
struct Bowl {
    center: Vec3,
    axis: Vec3,
    side: Vec3,
    side2: Vec3,
    radius: f32,
    roughness: f32,
    wedges: u32,
    seed: u32,
}

impl Bowl {
    /// Normalised distance from the impact: < 1 inside the bowl.
    fn depth(&self, p: Vec3) -> f32 {
        let o = p - self.center;
        let along = o.dot(self.axis);
        let lateral = o - self.axis * along;
        let d = (lateral.length_squared() + (along / BOWL_DEPTH).powi(2)).sqrt();
        // Smooth noise on the crack surface; a few voxels across, scaled with the bowl.
        let scale = 1.0 / (self.radius * 0.45).max(1.5);
        let wobble = 1.0 + self.roughness * 0.55 * smooth_noise(p * scale, self.seed);
        d / (self.radius * wobble)
    }

    /// Radial sector of the bowl; the boundaries curve with distance.
    fn wedge(&self, p: Vec3) -> u32 {
        if self.wedges <= 1 { return 0; }
        let o = p - self.center;
        let angle = o.dot(self.side2).atan2(o.dot(self.side)) / std::f32::consts::TAU + 0.5;
        let bend = self.roughness * 0.12 * smooth_noise(p * 0.35, self.seed ^ 0x9e37_79b9);
        (((angle + bend).rem_euclid(1.0)) * self.wedges as f32) as u32 % self.wedges
    }
}

/// Velocity of sand leaving a crack face of `cell`, m/s.
fn crack_velocity(world: &VoxelWorld, cell: IVec3, from: Vec3, out: Vec3, speed: f32, seed: u32) -> Vec3 {
    let up = world.up_at(from);
    let radial = (cell.as_vec3() + Vec3::splat(0.5) - from).normalize_or(out);
    let jitter = (rand3(cell, seed ^ 0x51ed_0001) - Vec3::splat(0.5)) * 0.4;
    (out * 0.7 + radial * 0.5 + up * 0.3 + jitter).normalize_or(out) * speed
}

/// One pickaxe blow on the static world. See the module docs.
pub fn strike(world: &mut VoxelWorld, event: &ImpactEvent, budget: StrikeBudget) -> StrikeOutcome {
    let mut out = StrikeOutcome::default();
    let direction = event.direction.normalize_or(Vec3::NEG_Y);
    let hit = world.materials().get(world.get(event.cell)).clone();
    if hit.state != MaterialState::Solid {
        return out;
    }
    if hit.hardness > event.max_hardness {
        out.too_hard = true;
        return out;
    }
    let hardness = hit.hardness.max(0.05);
    let ledger = world.fracture_ledger();
    // Volume the blow could crush if all its energy went into grinding.
    let volume = (event.energy / hardness).clamp(1.0, MAX_STRIKE_VOXELS);
    // More sand while chunks lead the balance, less while sand does; never all of either.
    let lead = (ledger.solid_share() - TARGET_SOLID_SHARE) as f32;
    let sand_share = (0.5 + lead * 1.5).clamp(0.15, 0.85);
    let center = event.point + direction * 0.5;
    let radius = (volume * 3.0 / (2.0 * std::f32::consts::PI * BOWL_DEPTH)).cbrt().max(event.radius + 0.5);
    let side = direction.any_orthonormal_vector();
    let bowl = Bowl {
        center,
        axis: direction,
        side,
        side2: direction.cross(side),
        radius,
        roughness: hit.crack_roughness,
        wedges: ((radius / 2.2).round() as u32).clamp(1, 5),
        seed: rand3(event.cell, event.seed ^ (event.tool as u32) << 24).x.to_bits(),
    };

    // Rock inside the bowl, nearest to the impact first.
    let reach = (radius * (1.0 + hit.crack_roughness * 0.6) + 1.5).ceil() as i32;
    let base = center.floor().as_ivec3();
    let mut inside: Vec<(f32, IVec3)> = Vec::new();
    for z in -reach..=reach { for y in -reach..=reach { for x in -reach..=reach {
        let cell = base + IVec3::new(x, y, z);
        let p = cell.as_vec3() + Vec3::splat(0.5);
        if (p - event.point).dot(direction) < -0.5 { continue; }
        let depth = bowl.depth(p);
        if depth >= 1.0 { continue; }
        let m = world.materials().get(world.get(cell));
        if m.state != MaterialState::Solid { continue; }
        if m.hardness > event.max_hardness { out.too_hard = true; continue; }
        inside.push((depth, cell));
    } } }
    inside.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1.z, a.1.y, a.1.x).cmp(&(b.1.z, b.1.y, b.1.x))));
    if inside.is_empty() {
        return out;
    }

    // Crush the core into sand, paying each voxel's hardness.
    let mut energy = event.energy;
    let mut crush_energy = event.energy * sand_share;
    let mut crushed = Vec::new();
    let crush_radius = event.radius.max(0.75);
    for &(_, cell) in &inside {
        let h = world.materials().get(world.get(cell)).hardness.max(0.05);
        let near_tool = (cell.as_vec3() + Vec3::splat(0.5)).distance(event.point) <= crush_radius + 0.5;
        if crush_energy < h && !(crushed.is_empty() && near_tool && energy >= h) { break; }
        crush_energy -= h;
        energy -= h;
        crushed.push(cell);
    }
    let out_dir = -direction;
    // determinism: ok — a Vec in crush order
    let chips: Vec<(IVec3, Vec3)> = crushed.iter().map(|&c| (c, crack_velocity(world, c, event.point, out_dir, event.chip_speed_m_s, bowl.seed))).collect();
    let release = world.spawn_granular_from_voxels(&chips, budget.max_grains);
    out.crushed = release.voxels();
    out.sand_kg += release.source_kg;
    let crushed: HashSet<IVec3> = crushed.into_iter().collect();

    // Crack bonds: the bowl's rim first (nearest first), then the radial cracks inside it.
    let in_bowl: HashMap<IVec3, f32> = inside.iter().filter(|(_, c)| !crushed.contains(c)).map(|&(d, c)| (c, d)).collect();
    let mut rim = Vec::new();
    let mut radial = Vec::new();
    // determinism: ok — bonds are sorted and deduplicated right after this loop
    for (&cell, &depth) in &in_bowl {
        for d in FACES {
            let n = cell + d;
            if !is_solid(world, n) || !bonded(world, cell, n) { continue; }
            let Some(key) = bond_key(cell, n) else { continue };
            match in_bowl.get(&n) {
                None => rim.push((depth, key, cell, n)),
                Some(_) if bowl.wedge(cell.as_vec3() + Vec3::splat(0.5)) != bowl.wedge(n.as_vec3() + Vec3::splat(0.5)) => {
                    if cell.to_array() < n.to_array() { radial.push((depth, key, cell, n)); }
                }
                Some(_) => {}
            }
        }
    }
    let order = |a: &(f32, (IVec3, usize), IVec3, IVec3), b: &(f32, (IVec3, usize), IVec3, IVec3)| {
        a.0.total_cmp(&b.0).then((a.1 .0.to_array(), a.1 .1).cmp(&(b.1 .0.to_array(), b.1 .1)))
    };
    rim.sort_by(order);
    rim.dedup_by(|a, b| a.1 == b.1);
    radial.sort_by(order);
    radial.dedup_by(|a, b| a.1 == b.1);
    for (_, (owner, axis), a, b) in rim.into_iter().chain(radial) {
        if energy <= 0.0 { break; }
        let strength = world.materials().get(world.get(a)).bond_strength.min(world.materials().get(world.get(b)).bond_strength).max(0.01);
        let left = (1.0 - world.cracks().damage(owner, axis)) * strength;
        if energy >= left {
            energy -= left;
            world.cracks_mut().break_bond(owner, axis);
            out.bonds_broken += 1;
        } else {
            world.cracks_mut().add_damage(owner, axis, energy / strength);
            energy = 0.0;
            out.bonds_damaged += 1;
        }
    }

    // Pieces that lost every bond to the massif.
    let mut anchored: HashSet<IVec3> = HashSet::new();
    let mut taken: HashSet<IVec3> = HashSet::new();
    let mut seeds: Vec<IVec3> = in_bowl.keys().copied().collect();
    seeds.sort_by_key(|c| (c.z, c.y, c.x));
    // Neighbours of the crushed core may now hang free as well.
    let mut crushed_cells: Vec<IVec3> = crushed.iter().copied().collect();
    crushed_cells.sort_unstable_by_key(|c| (c.z, c.y, c.x));
    for &c in &crushed_cells {
        for d in FACES { seeds.push(c + d); }
    }
    let mut pieces = Vec::new();
    for seed in seeds {
        if anchored.contains(&seed) || taken.contains(&seed) || !is_solid(world, seed) { continue; }
        match detached_component(world, seed, budget.max_component, &mut out.searched) {
            Some(cells) => {
                taken.extend(cells.iter().copied());
                pieces.push(cells);
            }
            None => { anchored.insert(seed); }
        }
    }
    let kick = fragment_kick(world, event);
    for cells in pieces {
        release_piece(world, cells, event, &bowl, kick, budget, &mut out);
    }
    let ledger = world.fracture_ledger_mut();
    ledger.solid_kg += out.fragment_kg;
    ledger.granular_kg += out.sand_kg;
    out
}

/// The same bounded kick is used for chunks fractured from terrain and for
/// chunks struck by the tool when they have already come to rest.
fn fragment_kick(world: &VoxelWorld, event: &ImpactEvent) -> Vec3 {
    let out_dir = -event.direction.normalize_or(Vec3::NEG_Y);
    (out_dir * 0.6 + world.up_at(event.point) * 0.4).normalize_or(out_dir) * event.chip_speed_m_s * 0.35
}

/// Turns one detached piece into sand on its crack faces (as far as the balance asks) and
/// rigid fragments from what is left. Pieces too small for a body become sand entirely.
fn release_piece(world: &mut VoxelWorld, cells: Vec<IVec3>, event: &ImpactEvent, bowl: &Bowl, kick: Vec3, budget: StrikeBudget, out: &mut StrikeOutcome) {
    let out_dir = -event.direction.normalize_or(Vec3::NEG_Y);
    let grind = |world: &mut VoxelWorld, cells: &[IVec3], out: &mut StrikeOutcome| {
        let chips: Vec<(IVec3, Vec3)> = cells.iter().map(|&c| (c, crack_velocity(world, c, event.point, out_dir, event.chip_speed_m_s, bowl.seed))).collect();
        let release = world.spawn_granular_from_voxels(&chips, budget.max_grains);
        out.crack_sand += release.voxels();
        out.sand_kg += release.source_kg;
    };
    if cells.len() < MIN_FRAGMENT_VOXELS {
        grind(world, &cells, out);
        return;
    }
    let piece_kg: f64 = cells.iter().map(|&c| world.voxel_kg(world.get(c))).sum();
    let ledger = world.fracture_ledger();
    let solid = ledger.solid_kg + out.fragment_kg;
    let sand = ledger.granular_kg + out.sand_kg;
    // Grinding `x` kg turns `solid + piece - x` vs `sand + x` into an even split.
    let want = ((solid + piece_kg - sand) * 0.5).clamp(0.0, piece_kg * MAX_CRACK_SAND_SHARE);
    let set: HashSet<IVec3> = cells.iter().copied().collect();
    // Crack faces: cells with a broken bond or an open face towards the impact side.
    let mut faces: Vec<(f32, IVec3)> = cells.iter().filter_map(|&c| {
        let cracked = FACES.iter().any(|&d| {
            let n = c + d;
            !set.contains(&n) && (world.get(n) == AIR || !bonded(world, c, n))
        });
        cracked.then(|| ((c.as_vec3() + Vec3::splat(0.5)).distance(event.point), c))
    }).collect();
    faces.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1.z, a.1.y, a.1.x).cmp(&(b.1.z, b.1.y, b.1.x))));
    let mut ground = Vec::new();
    let mut ground_kg = 0.0;
    for (_, c) in faces {
        if ground_kg >= want { break; }
        ground_kg += world.voxel_kg(world.get(c));
        ground.push(c);
    }
    grind(world, &ground, out);
    // Grinding faces can cut the piece apart: split what remains by its intact bonds.
    let removed: HashSet<IVec3> = ground.into_iter().collect();
    let mut left: Vec<IVec3> = cells.into_iter().filter(|c| !removed.contains(c)).collect();
    left.sort_by_key(|c| (c.z, c.y, c.x));
    let left_set: HashSet<IVec3> = left.iter().copied().collect();
    let mut done: HashSet<IVec3> = HashSet::new();
    for start in left {
        if done.contains(&start) { continue; }
        let mut part = vec![start];
        done.insert(start);
        let mut i = 0;
        while i < part.len() {
            let c = part[i];
            i += 1;
            for d in FACES {
                let n = c + d;
                if left_set.contains(&n) && !done.contains(&n) && bonded(world, c, n) {
                    done.insert(n);
                    part.push(n);
                }
            }
        }
        if part.len() < MIN_FRAGMENT_VOXELS {
            grind(world, &part, out);
            continue;
        }
        let kg: f64 = part.iter().map(|&c| world.voxel_kg(world.get(c))).sum();
        let spin = (rand3(part[0], bowl.seed ^ 0x7a11_0003) - Vec3::splat(0.5)) * 1.2;
        if let Some(id) = world.detach_fragment(&part, kick, spin) {
            out.fragments.push(id);
            out.fragment_kg += kg;
        } else {
            grind(world, &part, out);
        }
    }
}

/// A blow or a hard landing on a fragment: grinds the spot under it and cracks the piece across
/// a noisy plane through the impact. Parts that come apart become new fragments with the
/// parent's motion; parts too small become sand. Returns whether the fragment changed.
pub fn split_fragment(world: &mut VoxelWorld, index: usize, event: &ImpactEvent, _budget: StrikeBudget) -> StrikeOutcome {
    break_fragment(world, index, event, 0.35, true)
}

/// A drill on a fragment: grinds the rock nearest the bit into sand with all of the blow's
/// work and cracks nothing; whatever falls apart becomes separate fragments.
pub fn grind_fragment(world: &mut VoxelWorld, index: usize, event: &ImpactEvent) -> StrikeOutcome {
    break_fragment(world, index, event, 1.0, false)
}

/// `crush_share` of the energy grinds the contact spot, the rest cracks the piece when `crack`.
fn break_fragment(world: &mut VoxelWorld, index: usize, event: &ImpactEvent, crush_share: f32, crack_piece: bool) -> StrikeOutcome {
    let mut out = StrikeOutcome::default();
    let Some(fragment) = world.fragments().get(index).cloned() else { return out };
    let shape = fragment.shape.clone();
    let local_point = fragment.to_local(event.point);
    let local_dir = (fragment.rotation.inverse() * event.direction).normalize_or(Vec3::NEG_Y);
    let first = shape.cells.iter().copied().find(|&m| m != AIR).unwrap_or(AIR);
    let material = world.materials().get(first).clone();
    if material.hardness > event.max_hardness {
        out.too_hard = true;
        return out;
    }
    let hardness = material.hardness.max(0.05);
    let mut energy = event.energy;
    let seed = rand3(shape.size, event.seed ^ fragment.id as u32).x.to_bits();
    // Ground spot: nearest cells to the contact, about a third of the blow.
    let mut by_distance: Vec<(f32, usize)> = shape.cells.iter().enumerate().filter(|(_, &m)| m != AIR)
        .map(|(i, _)| (shape.center_of(i).distance(local_point), i)).collect();
    by_distance.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let crush_count = ((energy * crush_share / hardness) as usize).min(by_distance.len());
    let crushed: HashSet<usize> = by_distance.iter().take(crush_count).map(|&(_, i)| i).collect();
    energy -= crush_count as f32 * hardness;
    // Crack plane through the impact, containing the blow direction; bonds across it break.
    let normal = local_dir.cross(local_dir.any_orthonormal_vector()).normalize();
    let normal = Quat::from_axis_angle(local_dir, rand3(shape.size, seed).x * std::f32::consts::TAU) * normal;
    let side = |p: Vec3| (p - local_point).dot(normal) + material.crack_roughness * 1.5 * smooth_noise(p * 0.3, seed) > 0.0;
    let mut broken: HashSet<(u32, u8)> = shape.broken.iter().copied().collect();
    let mut crack: Vec<(f32, u32, u8)> = Vec::new();
    for (i, &m) in shape.cells.iter().enumerate() {
        if m == AIR || crushed.contains(&i) { continue; }
        let p = shape.cell(i);
        for (axis, &unit) in BOND_AXES.iter().enumerate() {
            let Some(j) = shape.index(p + unit) else { continue };
            if shape.cells[j] == AIR || crushed.contains(&j) || broken.contains(&(i as u32, axis as u8)) { continue; }
            if side(shape.center_of(i)) != side(shape.center_of(j)) {
                crack.push((shape.center_of(i).distance(local_point), i as u32, axis as u8));
            }
        }
    }
    crack.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    if !crack_piece { crack.clear(); }
    for (_, i, axis) in crack {
        if energy < material.bond_strength { break; }
        energy -= material.bond_strength;
        broken.insert((i, axis));
        out.bonds_broken += 1;
    }
    if crush_count == 0 && out.bonds_broken == 0 {
        return out;
    }
    // Components of what is left, through intact bonds.
    let bonded_local = |a: usize, b: usize| {
        let (pa, pb) = (shape.cell(a), shape.cell(b));
        let d = pb - pa;
        let (owner, axis) = match BOND_AXES.iter().position(|&u| u == d || u == -d) {
            Some(axis) if d[axis] > 0 => (a, axis),
            Some(axis) => (b, axis),
            None => return false,
        };
        !broken.contains(&(owner as u32, axis as u8))
    };
    let mut done = vec![false; shape.cells.len()];
    let mut parts: Vec<Vec<usize>> = Vec::new();
    for (start, &m) in shape.cells.iter().enumerate() {
        if m == AIR || done[start] || crushed.contains(&start) { continue; }
        done[start] = true;
        let mut part = vec![start];
        let mut k = 0;
        while k < part.len() {
            let c = part[k];
            k += 1;
            for d in FACES {
                let Some(n) = shape.index(shape.cell(c) + d) else { continue };
                if shape.cells[n] != AIR && !done[n] && !crushed.contains(&n) && bonded_local(c, n) {
                    done[n] = true;
                    part.push(n);
                }
            }
        }
        parts.push(part);
    }
    let fragment = world.take_fragment(index);
    let voxel_m = world.body().voxel_m();
    let out_dir = -event.direction.normalize_or(Vec3::NEG_Y);
    // Sand from the crushed spot and tiny parts, released at their world positions.
    let mut sand: Vec<usize> = crushed.iter().copied().collect();
    let mut bodies = Vec::new();
    for part in parts {
        if part.len() < MIN_FRAGMENT_VOXELS { sand.extend(part); } else { bodies.push(part); }
    }
    sand.sort_unstable();
    let mut sand_cells = 0;
    for i in sand {
        let m = shape.cells[i];
        let product = world.materials().get(m).fracture_product;
        let world_pos = fragment.to_world(shape.center_of(i));
        let velocity = fragment.velocity * voxel_m + (out_dir + (rand3(shape.cell(i), seed) - Vec3::splat(0.5)) * 0.6).normalize_or(out_dir) * event.chip_speed_m_s * 0.5;
        out.sand_kg += world.voxel_kg(m);
        if world.materials().is_granular(product) {
            let normal = (fragment.rotation * shape.source_normal(i)).normalize_or(out_dir);
            world.launch_grain_with_normal(world_pos.floor().as_ivec3(), product, velocity, normal);
            sand_cells += 1;
        }
    }
    out.crack_sand = sand_cells;
    // Tool strikes supply the ordinary fracture kick. Collision-only breaks
    // (tool 0) and grinding do not receive additional launch energy.
    let kick = if crack_piece && event.tool != 0 { fragment_kick(world, event) } else { Vec3::ZERO };
    for part in bodies {
        let lo = part.iter().map(|&i| shape.cell(i)).reduce(IVec3::min).unwrap();
        let hi = part.iter().map(|&i| shape.cell(i)).reduce(IVec3::max).unwrap();
        let size = hi - lo + IVec3::ONE;
        let mut cells = vec![AIR; (size.x * size.y * size.z) as usize];
        let index_in = |p: IVec3| (p.x + p.y * size.x + p.z * size.x * size.y) as usize;
        let members: HashSet<usize> = part.iter().copied().collect();
        let mut kept = Vec::new();
        for &i in &part {
            let p = shape.cell(i);
            cells[index_in(p - lo)] = shape.cells[i];
            for (axis, &unit) in BOND_AXES.iter().enumerate() {
                if broken.contains(&(i as u32, axis as u8)) && shape.index(p + unit).is_some_and(|j| members.contains(&j)) {
                    kept.push((index_in(p - lo) as u32, axis as u8));
                }
            }
        }
        let Some(new_shape) = FragmentShape::new(size, cells, kept, world.materials(), voxel_m) else { continue };
        let com_world = fragment.to_world(lo.as_vec3() + new_shape.com);
        // A rigid part keeps the parent's velocity at its own centre of mass.
        let velocity = fragment.velocity + fragment.angular_velocity.cross(com_world - fragment.position);
        out.fragment_kg += new_shape.mass_kg;
        let id = world.add_fragment(new_shape, com_world, fragment.rotation, velocity * voxel_m + kick, fragment.angular_velocity);
        out.fragments.push(id);
    }
    // A pickaxe chunk that cracks into sand moves between the pickaxe's buckets; drilling is
    // not fracturing and leaves the pickaxe's balance alone.
    if crack_piece {
        let ledger = world.fracture_ledger_mut();
        ledger.solid_kg -= out.sand_kg;
        ledger.granular_kg += out.sand_kg;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_world::test_util::small_world;

    /// A block of `material` floating above the surface, so only the strike shapes it.
    fn block(world: &mut VoxelWorld, name: &str, size: i32) -> (IVec3, vi_core::MaterialId) {
        let rock = world.materials().require(name).unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 40.0)).floor().as_ivec3();
        for x in 0..size { for y in 0..size { for z in 0..size { world.set(base + IVec3::new(x, y, z), rock); } } }
        (base, rock)
    }

    fn event(cell: IVec3, energy: f32, seed: u32) -> ImpactEvent {
        ImpactEvent {
            cell,
            point: cell.as_vec3() + Vec3::new(0.5, 1.0, 0.5),
            direction: Vec3::NEG_Y,
            energy,
            radius: 1.0,
            tool: 1,
            seed,
            max_hardness: 7.0,
            chip_speed_m_s: 0.7,
        }
    }

    fn solid_cells(world: &VoxelWorld, base: IVec3, size: i32) -> u32 {
        let mut n = 0;
        for x in -2..size + 2 { for y in -2..size + 2 { for z in -2..size + 2 {
            n += is_solid(world, base + IVec3::new(x, y, z)) as u32;
        } } }
        n
    }

    #[test]
    fn a_strike_breaks_off_coherent_chunks_and_conserves_mass() {
        let mut world = small_world(160);
        let size = 24;
        let (base, _) = block(&mut world, "breccia", size);
        let before = solid_cells(&world, base, size);
        let top = base + IVec3::new(size / 2, size - 1, size / 2);
        let out = strike(&mut world, &event(top, 300.0, 7), StrikeBudget::default());
        assert!(out.crushed > 0, "{out:?}");
        assert!(!out.fragments.is_empty(), "the blow should break off chunks: {out:?}");
        let in_fragments: u32 = world.fragments().iter().map(|f| f.shape.count).sum();
        assert!(world.fragments().iter().all(|f| f.shape.count as usize >= MIN_FRAGMENT_VOXELS));
        let loose = world.grain_count() as u32 + {
            let product = world.materials().require("breccia_rubble").unwrap();
            let mut n = 0;
            for x in -2..size + 2 { for y in -2..size + 2 { for z in -2..size + 2 {
                n += (world.get(base + IVec3::new(x, y, z)) == product) as u32;
            } } }
            n
        };
        assert_eq!(solid_cells(&world, base, size) + in_fragments + loose, before, "every voxel is rock, chunk or sand");
        assert_eq!(in_fragments + out.broken(), before - solid_cells(&world, base, size));
    }

    #[test]
    fn a_pickaxe_strike_launches_chunks_over_successive_ticks() {
        let mut world = small_world(160);
        let size = 24;
        let (base, _) = block(&mut world, "breccia", size);
        let top = base + IVec3::new(size / 2, size - 1, size / 2);
        let out = strike(&mut world, &event(top, 300.0, 7), StrikeBudget::default());
        assert!(!out.fragments.is_empty());
        let initial: Vec<_> = world.fragments().iter().map(|f| (f.id, f.position)).collect();
        let mut upward_ticks = vec![0; initial.len()];
        let mut previous = initial.clone();
        for _ in 0..4 {
            crate::fragments::step_fragments(&mut world, 1.0/30.0, &[]);
            for (i, &(id, start)) in initial.iter().enumerate() {
                let f = &world.fragments()[world.fragment_index(id).expect("fragment survives launch")];
                assert!(!f.sleeping, "freshly struck chunk froze: {}", f.id);
                assert!(f.position.distance(previous[i].1) < 1.0, "chunk jumped multiple voxels in a tick");
                if (f.position - previous[i].1).dot(world.up_at(start)) > 0.0 { upward_ticks[i] += 1; }
                previous[i].1 = f.position;
            }
        }
        // Upward movement remains visible over more than one simulation tick.
        assert!(upward_ticks.iter().all(|&ticks| ticks >= 2), "{upward_ticks:?}");
        let mass: f64 = world.fragments().iter().map(|f| f.shape.mass_kg).sum();
        assert!((mass - out.fragment_kg).abs() < 1e-6 * mass);
    }

    #[test]
    fn striking_a_sleeping_chunk_gives_the_new_pieces_an_upward_kick() {
        let mut world = small_world(160);
        let size = 8;
        let (base, _) = block(&mut world, "breccia", size);
        let mut cells = Vec::new();
        for x in 0..size { for y in 0..size { for z in 0..size { cells.push(base + IVec3::new(x,y,z)); } } }
        world.detach_fragment(&cells, Vec3::ZERO, Vec3::ZERO).unwrap();
        world.fragments_mut()[0].sleeping = true;
        let mass = world.fragments()[0].shape.mass_kg;
        let top = base + IVec3::new(size/2,size-1,size/2);
        let blow = event(top, 200.0, 7);
        let up = world.up_at(blow.point);
        let out = split_fragment(&mut world,0,&blow,StrikeBudget::default());
        assert!(!out.fragments.is_empty(), "{out:?}");
        assert!(world.fragments().iter().all(|f| !f.sleeping && f.velocity.dot(up) * world.body().voxel_m() > 0.1));
        assert!((out.fragment_kg + out.sand_kg - mass).abs() < 1e-6 * mass);
    }

    #[test]
    fn a_series_of_strikes_splits_the_broken_mass_about_evenly() {
        for name in ["breccia", "anorthosite", "basalt"] {
            let mut world = small_world(160);
            let size = 28;
            let (base, _) = block(&mut world, name, size);
            for k in 0..12 {
                let x = 4 + (k * 7) % (size - 8);
                let z = 4 + (k * 11) % (size - 8);
                // Strike the current top of the column.
                let mut y = size - 1;
                while y > 0 && !is_solid(&world, base + IVec3::new(x, y, z)) { y -= 1; }
                strike(&mut world, &event(base + IVec3::new(x, y, z), 250.0, k as u32), StrikeBudget::default());
            }
            let ledger = world.fracture_ledger();
            let share = ledger.solid_share();
            eprintln!("{name}: chunk share {share:.3}, fragments {}", world.fragment_count());
            assert!(ledger.solid_kg > 0.0 && ledger.granular_kg > 0.0, "{name}: {ledger:?}");
            assert!((0.4..=0.6).contains(&share), "{name}: chunk share {share:.2} ({ledger:?})");
        }
    }

    #[test]
    fn strikes_are_deterministic() {
        let run = || {
            let mut world = small_world(160);
            let (base, _) = block(&mut world, "anorthosite", 20);
            let mut log = Vec::new();
            for k in 0..4 {
                let out = strike(&mut world, &event(base + IVec3::new(10, 19, 6 + k * 3), 200.0, k as u32), StrikeBudget::default());
                log.push((out.crushed, out.crack_sand, out.fragments.len(), out.bonds_broken));
            }
            let poses: Vec<_> = world.fragments().iter().map(|f| (f.position.to_array(), f.shape.count)).collect();
            (log, poses, world.cracks().export())
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn the_connectivity_search_stops_at_the_massif() {
        let mut world = small_world(160);
        let (base, _) = block(&mut world, "anorthosite", 30);
        let mut visited = 0;
        assert!(detached_component(&world, base + IVec3::splat(15), 500, &mut visited).is_none());
        assert!(visited <= 501);
    }

    #[test]
    fn a_piece_cut_across_a_region_boundary_detaches_whole() {
        let mut world = small_world(160);
        let rock = world.materials().require("anorthosite").unwrap();
        // A 4x3x3 bar straddling a 32-voxel region boundary in x.
        let surface = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 40.0)).floor().as_ivec3();
        let start = IVec3::new((surface.x >> 5 << 5) + 30, surface.y, surface.z);
        let mut cells = Vec::new();
        for x in 0..4 { for y in 0..3 { for z in 0..3 { cells.push(start + IVec3::new(x, y, z)); } } }
        for &c in &cells { world.set(c, rock); }
        let mut visited = 0;
        let piece = detached_component(&world, cells[0], 500, &mut visited).expect("free-floating bar");
        assert_eq!(piece.len(), cells.len());
        // Bonded to a big block on the other side, it is anchored.
        for y in -4..8 { for z in -4..8 { for x in 4..20 { world.set(start + IVec3::new(x, y, z), rock); } } }
        assert!(detached_component(&world, cells[0], 500, &mut visited).is_none());
    }
}
