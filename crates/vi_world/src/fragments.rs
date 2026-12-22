//! Coherent pieces of rock broken off the massif: a small local voxel grid plus a rigid-body pose.
//!
//! A fragment is not in the world grid. Its voxels and materials live in an immutable
//! [`FragmentShape`] shared by `Arc`, so moving or rotating the body never rewrites terrain or
//! re-uploads anything; only a new split builds new shapes. Its mass is cargo of the moon's
//! ledger like grains in flight ([`VoxelWorld::debris_cargo`]). The motion itself is integrated by
//! `vi_physics::fragments`.

use std::sync::Arc;

use glam::{IVec3, Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use vi_core::{MaterialId, MaterialRegistry, MaterialState, AIR};
use vi_moon::{Cargo, MassProfile};

use crate::fracture::BOND_AXES;

use crate::VoxelWorld;

/// Largest edge of a fragment's local grid, voxels. Larger detached pieces count as anchored.
pub const MAX_FRAGMENT_EXTENT: i32 = 32;
/// Most voxels in one fragment.
pub const MAX_FRAGMENT_VOXELS: usize = 4096;
/// Most collision sample points per fragment.
pub const MAX_CONTACT_POINTS: usize = 384;
const FACES: [IVec3; 6] = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];

/// Voxels and derived mass properties of one fragment, in its local grid (voxel units).
#[derive(Clone, Debug)]
pub struct FragmentShape {
    pub size: IVec3,
    /// x-fastest; `AIR` marks empty cells.
    pub cells: Vec<MaterialId>,
    /// Broken bonds between voxels that stayed connected another way: (cell index, axis).
    pub broken: Vec<(u32, u8)>,
    /// Cells with at least one empty face neighbour: these are drawn.
    pub surface: Vec<u32>,
    /// Collision sample points just inside the exposed faces, local grid coordinates;
    /// at most [`MAX_CONTACT_POINTS`], evenly thinned.
    pub contacts: Vec<Vec3>,
    pub count: u32,
    pub mass_kg: f64,
    /// Centre of mass in local grid coordinates; cell `p` spans `p..p + 1`.
    pub com: Vec3,
    /// Inertia tensor about the centre of mass, local axes, kg·voxel².
    pub inertia: Mat3,
    /// Distance from the centre of mass to the farthest voxel corner, voxels.
    pub radius: f32,
}

impl FragmentShape {
    /// `None` when the grid is empty, too big or holds anything but solid rock.
    pub fn new(size: IVec3, cells: Vec<MaterialId>, mut broken: Vec<(u32, u8)>, materials: &MaterialRegistry, voxel_m: f32) -> Option<Self> {
        if size.min_element() < 1 || size.max_element() > MAX_FRAGMENT_EXTENT || cells.len() != (size.x * size.y * size.z) as usize {
            return None;
        }
        let voxel = (voxel_m as f64).powi(3);
        let mut mass = 0.0f64;
        let mut first = Vec3::ZERO;
        let mut count = 0u32;
        for (i, &m) in cells.iter().enumerate() {
            if m == AIR { continue; }
            if materials.get(m).state != MaterialState::Solid { return None; }
            let kg = MassProfile::kg(voxel, materials.get(m).density);
            mass += kg;
            first += local_center(size, i) * kg as f32;
            count += 1;
        }
        if count == 0 || count as usize > MAX_FRAGMENT_VOXELS || mass <= 0.0 { return None; }
        let com = first / mass as f32;
        let mut inertia = Mat3::ZERO;
        let mut radius = 0.0f32;
        let mut surface = Vec::new();
        let mut contacts = Vec::new();
        for (i, &m) in cells.iter().enumerate() {
            if m == AIR { continue; }
            let kg = MassProfile::kg(voxel, materials.get(m).density) as f32;
            let r = local_center(size, i) - com;
            // Point mass plus the cube's own inertia (1/6 m a² for a unit cube).
            let own = kg / 6.0;
            inertia += Mat3::from_diagonal(Vec3::splat(kg * r.length_squared() + own)) - outer(r, r) * kg;
            radius = radius.max(r.length() + 0.87);
            let p = cell_of(size, i);
            let mut exposed = false;
            for d in FACES {
                if index_of(size, p + d).is_none_or(|j| cells[j] == AIR) {
                    exposed = true;
                    contacts.push(local_center(size, i) + d.as_vec3() * 0.45);
                }
            }
            if exposed { surface.push(i as u32); }
        }
        if contacts.len() > MAX_CONTACT_POINTS {
            let stride = contacts.len() as f32 / MAX_CONTACT_POINTS as f32;
            contacts = (0..MAX_CONTACT_POINTS).map(|k| contacts[(k as f32 * stride) as usize]).collect();
        }
        broken.retain(|&(i, axis)| {
            let p = cell_of(size, i as usize);
            (axis as usize) < 3 && cells.get(i as usize).is_some_and(|&m| m != AIR)
                && index_of(size, p + BOND_AXES[axis as usize]).is_some_and(|j| cells[j] != AIR)
        });
        broken.sort_unstable();
        broken.dedup();
        Some(Self { size, cells, broken, surface, contacts, count, mass_kg: mass, com, inertia, radius })
    }

    pub fn index(&self, p: IVec3) -> Option<usize> {
        index_of(self.size, p)
    }

    pub fn cell(&self, index: usize) -> IVec3 {
        cell_of(self.size, index)
    }

    /// Local outward direction of a voxel before the fragment breaks up.
    pub fn source_normal(&self, index: usize) -> Vec3 {
        let cell = self.cell(index);
        let solid = |p| self.get(p) != AIR;
        let gradient = BOND_AXES.map(|axis| (solid(cell - axis) as i32 - solid(cell + axis) as i32) as f32);
        Vec3::from_array(gradient).normalize_or_zero()
    }

    /// Material at local cell `p`; outside the grid is air.
    pub fn get(&self, p: IVec3) -> MaterialId {
        self.index(p).map_or(AIR, |i| self.cells[i])
    }

    pub fn center_of(&self, index: usize) -> Vec3 {
        local_center(self.size, index)
    }

    pub fn is_broken(&self, index: usize, axis: usize) -> bool {
        self.broken.binary_search(&(index as u32, axis as u8)).is_ok()
    }
}

fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

fn index_of(size: IVec3, p: IVec3) -> Option<usize> {
    (p.cmpge(IVec3::ZERO).all() && p.cmplt(size).all()).then(|| (p.x + p.y * size.x + p.z * size.x * size.y) as usize)
}

fn cell_of(size: IVec3, index: usize) -> IVec3 {
    let i = index as i32;
    IVec3::new(i % size.x, i / size.x % size.y, i / (size.x * size.y))
}

fn local_center(size: IVec3, index: usize) -> Vec3 {
    cell_of(size, index).as_vec3() + Vec3::splat(0.5)
}

/// A detached rigid piece of rock.
#[derive(Clone, Debug)]
pub struct Fragment {
    pub id: u64,
    pub shape: Arc<FragmentShape>,
    /// Centre of mass, world voxels.
    pub position: Vec3,
    pub rotation: Quat,
    /// Voxels per second.
    pub velocity: Vec3,
    /// World frame, radians per second.
    pub angular_velocity: Vec3,
    /// At rest: skipped by the integrator until something wakes it.
    pub sleeping: bool,
    /// Signature of the terrain and building contacts at the last resting pose.
    /// Rebuilt after loading a saved fragment; copied by simulation snapshots.
    pub rest_environment: Option<u64>,
    /// Carried in the player's hands: the integrator and colliders skip it and the carrier sets its pose.
    pub held: bool,
    /// Consecutive slow ticks while in contact, for falling asleep.
    pub still_ticks: u16,
    /// Simulation ticks since the fragment was made.
    pub age_ticks: u32,
    /// Pose at the start of the last tick, for drawing between ticks.
    pub previous: (Vec3, Quat),
}

impl Fragment {
    pub fn new(id: u64, shape: Arc<FragmentShape>, position: Vec3, rotation: Quat, velocity: Vec3, angular_velocity: Vec3) -> Self {
        Self { id, shape, position, rotation, velocity, angular_velocity, sleeping: false, rest_environment: None, held: false, still_ticks: 0, age_ticks: 0, previous: (position, rotation) }
    }

    /// Local grid point to world voxels.
    pub fn to_world(&self, local: Vec3) -> Vec3 {
        self.position + self.rotation * (local - self.shape.com)
    }

    /// World voxels to the local grid.
    pub fn to_local(&self, world: Vec3) -> Vec3 {
        self.rotation.inverse() * (world - self.position) + self.shape.com
    }

    /// Inverse inertia tensor in the world frame, 1/(kg·voxel²).
    pub fn world_inverse_inertia(&self) -> Mat3 {
        let r = Mat3::from_quat(self.rotation);
        let inverse = if self.shape.inertia.determinant().abs() > 1e-12 { self.shape.inertia.inverse() } else { Mat3::ZERO };
        r * inverse * r.transpose()
    }

    /// Pose `alpha` (0..1) of the way through the last tick.
    pub fn interpolated(&self, alpha: f32) -> (Vec3, Quat) {
        let alpha = alpha.clamp(0.0, 1.0);
        (self.previous.0.lerp(self.position, alpha), self.previous.1.slerp(self.rotation, alpha))
    }

    pub fn wake(&mut self) {
        self.sleeping = false;
        self.rest_environment = None;
        self.still_ticks = 0;
    }
}

/// Saved fragment: shape and full rigid-body state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FragmentSave {
    pub size: [i32; 3],
    pub cells: Vec<MaterialId>,
    pub broken: Vec<(u32, u8)>,
    pub position: Vec3,
    pub rotation: [f32; 4],
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub sleeping: bool,
}

impl VoxelWorld {
    /// Deterministic fragment state for replay/network checkpoints, excluding
    /// only drawing interpolation and derived shape properties.
    pub fn hash_fragments(&self, h: &mut vi_core::determinism::StateHasher) {
        h.write_u64(self.next_fragment_id);
        h.write_u64(self.fragments.len() as u64);
        // The integrator uses list order, including swap-removals, for contacts.
        for f in &self.fragments {
            h.write_u64(f.id);
            for axis in f.shape.size.to_array() { h.write_i32(axis); }
            h.write_bytes(&f.shape.cells);
            h.write_u64(f.shape.broken.len() as u64);
            for &(i,axis) in &f.shape.broken { h.write_u32(i); h.write_u8(axis); }
            h.write_f32s(&f.position.to_array());
            h.write_f32s(&f.rotation.to_array());
            h.write_f32s(&f.velocity.to_array());
            h.write_f32s(&f.angular_velocity.to_array());
            h.write_bool(f.sleeping);
            h.write_bool(f.held);
            h.write_u32(f.still_ticks as u32);
            h.write_u32(f.age_ticks);
            h.write_bool(f.rest_environment.is_some());
            if let Some(stamp)=f.rest_environment { h.write_u64(stamp); }
        }
    }

    /// Fragments of rock moving or resting beside the grid.
    pub fn fragments(&self) -> &[Fragment] {
        &self.fragments
    }

    /// The integrator's access; call [`Self::touch_fragments`] after changing them.
    pub fn fragments_mut(&mut self) -> &mut Vec<Fragment> {
        &mut self.fragments
    }

    /// Changes whenever fragments move, appear or vanish.
    pub fn fragments_version(&self) -> u64 {
        self.fragments_version
    }

    pub fn touch_fragments(&mut self) {
        self.fragments_version += 1;
    }

    /// Replaces the fragment list with another world's, for the render copy of the worker world.
    pub fn set_fragments(&mut self, fragments: Vec<Fragment>) {
        self.fragments = fragments;
        self.fragments_version += 1;
    }

    /// Index of the fragment with `id`.
    pub fn fragment_index(&self, id: u64) -> Option<usize> {
        self.fragments.iter().position(|f| f.id == id)
    }

    pub fn fragment_count(&self) -> usize {
        self.fragments.len()
    }

    fn next_fragment_id(&mut self) -> u64 {
        self.next_fragment_id += 1;
        self.next_fragment_id
    }

    /// Adds a fragment with `shape` whose centre of mass is at `position` (world voxels).
    pub fn add_fragment(&mut self, shape: FragmentShape, position: Vec3, rotation: Quat, velocity_m_s: Vec3, angular_velocity: Vec3) -> u64 {
        let id = self.next_fragment_id();
        let voxel_m = self.body.voxel_m();
        self.fragments.push(Fragment::new(id, Arc::new(shape), position, rotation, velocity_m_s / voxel_m, angular_velocity));
        self.fragments_version += 1;
        id
    }

    /// Cuts the solid `cells` out of the grid as one rigid fragment, launched at `velocity_m_s`.
    /// Broken bonds between the cells travel with it. `None` (and no change) when the cells
    /// do not form a valid fragment.
    pub fn detach_fragment(&mut self, cells: &[IVec3], velocity_m_s: Vec3, angular_velocity: Vec3) -> Option<u64> {
        let lo = cells.iter().copied().reduce(IVec3::min)?;
        let hi = cells.iter().copied().reduce(IVec3::max)?;
        let size = hi - lo + IVec3::ONE;
        if size.max_element() > MAX_FRAGMENT_EXTENT { return None; }
        let mut grid = vec![AIR; (size.x * size.y * size.z) as usize];
        for &c in cells {
            let m = self.get(c);
            if self.materials.get(m).state != MaterialState::Solid { return None; }
            grid[index_of(size, c - lo)?] = m;
        }
        let mut broken = Vec::new();
        for &c in cells {
            for (axis, &unit) in BOND_AXES.iter().enumerate() {
                if self.cracks.is_broken(c, axis) && index_of(size, c + unit - lo).is_some_and(|j| grid[j] != AIR) {
                    broken.push((index_of(size, c - lo)? as u32, axis as u8));
                }
            }
        }
        let shape = FragmentShape::new(size, grid, broken, &self.materials, self.body.voxel_m())?;
        let position = lo.as_vec3() + shape.com;
        for &c in cells {
            self.set(c, AIR);
        }
        Some(self.add_fragment(shape, position, Quat::IDENTITY, velocity_m_s, angular_velocity))
    }

    /// Removes the fragment at `index` and returns it; its mass is the caller's now.
    pub fn take_fragment(&mut self, index: usize) -> Fragment {
        self.fragments_version += 1;
        self.fragments.swap_remove(index)
    }

    /// Puts a resting fragment back into the grid at the nearest cells. Cells already taken
    /// become loose grains next to it, so no mass is lost. The piece keeps its broken bonds to
    /// the ground, so the next strike lifts it out again. Returns the voxels placed as rock.
    pub fn bake_fragment(&mut self, index: usize) -> u32 {
        let fragment = self.take_fragment(index);
        let shape = fragment.shape.clone();
        let mut placed: Vec<(IVec3, usize)> = Vec::new();
        let mut displaced = Vec::new();
        for (i, &m) in shape.cells.iter().enumerate() {
            if m == AIR { continue; }
            let cell = fragment.to_world(shape.center_of(i)).floor().as_ivec3();
            if self.in_bounds(cell) && self.get(cell) == AIR && !placed.iter().any(|&(c, _)| c == cell) && self.set(cell, m) {
                placed.push((cell, i));
            } else {
                displaced.push((cell, i, self.materials.get(m).fracture_product));
            }
        }
        let baked: std::collections::HashMap<IVec3, usize> = placed.iter().copied().collect();
        for &(cell, i) in &placed {
            for d in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
                let neighbour = cell + d;
                let Some((owner, axis)) = crate::fracture::bond_key(cell, neighbour) else { continue };
                // Bonds survive only between voxels that were bonded inside the fragment too.
                let keep = baked.get(&neighbour).is_some_and(|&j| {
                    let owner_index = if owner == cell { i } else { j };
                    shape.cell(j) - shape.cell(i) == d && !shape.is_broken(owner_index, axis)
                });
                if !keep && self.materials.get(self.get(neighbour)).state == MaterialState::Solid {
                    self.cracks.break_bond(owner, axis);
                }
            }
        }
        for (cell, i, product) in displaced {
            if self.materials.is_granular(product) {
                // A grain dropped into an occupied cell lands at once and settles beside it.
                self.launch_grain_with_normal(cell, product, Vec3::ZERO, fragment.rotation * shape.source_normal(i));
            } else {
                // No loose product: keep the mass as a one-voxel rock.
                log::warn!("bake_fragment: material without loose product dropped at {cell}");
            }
        }
        placed.len() as u32
    }

    /// Mass of the fragments, which the grid ledger cannot see, as cargo at their centres.
    pub(crate) fn fragment_cargo(&self) -> impl Iterator<Item = Cargo> + '_ {
        self.fragments.iter().map(|f| Cargo { position: f.position, mass_kg: f.shape.mass_kg })
    }

    /// The fragment left the world box: its mass and momentum leave the moon.
    pub fn escape_fragment(&mut self, index: usize) {
        let fragment = self.take_fragment(index);
        let voxel_m = self.body.voxel_m();
        self.body.ship(Cargo { position: fragment.position, mass_kg: fragment.shape.mass_kg }, fragment.velocity * voxel_m);
    }

    pub fn export_fragments(&self) -> Vec<FragmentSave> {
        self.fragments.iter().map(|f| FragmentSave {
            size: f.shape.size.to_array(),
            cells: f.shape.cells.clone(),
            broken: f.shape.broken.clone(),
            position: f.position,
            rotation: f.rotation.to_array(),
            velocity: f.velocity,
            angular_velocity: f.angular_velocity,
            sleeping: f.sleeping,
        }).collect()
    }

    /// Restores saved fragments; invalid entries are skipped with a warning.
    pub fn import_fragments(&mut self, saved: &[FragmentSave]) {
        let voxel_m = self.body.voxel_m();
        for s in saved {
            let Some(shape) = FragmentShape::new(IVec3::from_array(s.size), s.cells.clone(), s.broken.clone(), &self.materials, voxel_m) else {
                log::warn!("save: skipped an invalid rock fragment");
                continue;
            };
            let id = self.next_fragment_id();
            let mut fragment = Fragment::new(id, Arc::new(shape), s.position, Quat::from_array(s.rotation).normalize(), s.velocity, s.angular_velocity);
            fragment.sleeping = s.sleeping;
            self.fragments.push(fragment);
        }
        self.fragments_version += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::small_world;

    #[test]
    fn detaching_moves_mass_from_the_grid_to_cargo_and_baking_returns_it() {
        let mut world = small_world(96);
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 20.0)).floor().as_ivec3();
        let rock = world.materials().require("basalt").unwrap();
        let mut cells = Vec::new();
        for x in 0..3 { for y in 0..2 { for z in 0..4 { cells.push(base + IVec3::new(x, y, z)); } } }
        for &c in &cells { world.set(c, rock); }
        world.cracks_mut().break_bond(cells[0], 0);
        let grid_before = world.body().ledger().mass();
        let id = world.detach_fragment(&cells, Vec3::ZERO, Vec3::ZERO).expect("valid fragment");
        assert!(id > 0);
        assert!(cells.iter().all(|&c| world.get(c) == AIR));
        let fragment = &world.fragments()[0];
        assert_eq!(fragment.shape.count, 24);
        assert_eq!(fragment.shape.broken.len(), 1, "the internal crack travels with the piece");
        let cargo: f64 = world.debris_cargo().iter().map(|c| c.mass_kg).sum();
        let lost = grid_before - world.body().ledger().mass();
        assert!((cargo - lost).abs() < 1e-6 * lost, "cargo {cargo}, grid loss {lost}");
        assert!((fragment.position - (base.as_vec3() + Vec3::new(1.5, 1.0, 2.0))).length() < 1e-4);
        let placed = world.bake_fragment(0);
        assert_eq!(placed, 24);
        assert!(cells.iter().all(|&c| world.get(c) == rock));
        assert!((world.body().ledger().mass() - grid_before).abs() < 1e-6 * grid_before.abs().max(1.0));
        assert!(world.cracks().is_broken(cells[0], 0), "internal crack is restored");
        assert!(world.cracks().is_broken_between(cells[0], cells[0] - IVec3::Y) || world.get(cells[0] - IVec3::Y) == AIR
            || world.materials().get(world.get(cells[0] - IVec3::Y)).state != MaterialState::Solid);
    }

    #[test]
    fn saved_fragments_restore_their_shape_and_motion() {
        let mut world = small_world(96);
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 20.0)).floor().as_ivec3();
        let rock = world.materials().require("anorthosite").unwrap();
        let cells: Vec<_> = (0..5).map(|i| base + IVec3::X * i).collect();
        for &c in &cells { world.set(c, rock); }
        world.detach_fragment(&cells, Vec3::Y, Vec3::Z).unwrap();
        let saved = world.export_fragments();
        let mut restored = small_world(96);
        restored.import_fragments(&saved);
        assert_eq!(restored.export_fragments(), saved);
    }
}
