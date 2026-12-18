//! Sparse face bonds of solid rock: broken bonds (cracks) and accumulated damage.
//!
//! Untouched rock stores nothing: a bond is intact unless an entry says otherwise. A cell owns
//! the bonds to its +X, +Y and +Z neighbours, so every bond is stored once. Entries are grouped
//! by 8³ chunk, the same unit the renderer and the simulation use. Cracks survive saves and
//! never heal; a cell that stops being solid drops its bonds, and a new solid cell starts intact.
//!
//! [`VoxelWorld::spawn_granular_from_voxels`] is the one operation that turns solid voxels into loose
//! matter in flight, so drill, pickaxe and fragment crushing share one mass-conserving path.

use std::collections::{BTreeMap, HashMap};

use glam::{IVec3, Vec3};
use serde::{Deserialize, Serialize};
use vi_core::noise::rand3;
use vi_core::{MaterialId, MaterialState, AIR};

use crate::VoxelWorld;

/// Unit offsets of the canonical bonds owned by a cell, indexed by axis.
pub const BOND_AXES: [IVec3; 3] = [IVec3::X, IVec3::Y, IVec3::Z];
/// Edge of the chunk that groups bond entries, voxels.
const GROUP_SHIFT: i32 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct CellBonds {
    /// Bit `axis` set: the bond to the `+axis` neighbour is broken.
    broken: u8,
    /// Damage of each intact bond, 0..255 of its strength.
    damage: [u8; 3],
}

impl CellBonds {
    fn is_empty(&self) -> bool {
        self.broken == 0 && self.damage == [0; 3]
    }
}

/// One saved bond entry: owner cell, broken bits and damage per axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BondSave {
    pub cell: [i32; 3],
    pub broken: u8,
    pub damage: [u8; 3],
}

/// Cumulative mass balance of rock broken by fracturing tools, kg of source rock.
/// The pickaxe steers its chunk/sand split with it; the drill does not touch it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FractureLedger {
    /// Rock that left the massif as coherent fragments.
    pub solid_kg: f64,
    /// Rock that left as loose matter.
    pub granular_kg: f64,
}

impl FractureLedger {
    /// Share of the broken mass that became fragments, 0..1; 0.5 with nothing broken yet.
    pub fn solid_share(&self) -> f64 {
        let total = self.solid_kg + self.granular_kg;
        if total > 0.0 { self.solid_kg / total } else { 0.5 }
    }
}

/// Sparse bond state of the whole world.
#[derive(Clone, Default, Debug)]
pub struct CrackField {
    groups: HashMap<IVec3, BTreeMap<u16, CellBonds>>,
    entries: usize,
}

fn split(cell: IVec3) -> (IVec3, u16) {
    let group = cell >> GROUP_SHIFT;
    let local = cell - (group << GROUP_SHIFT);
    (group, (local.x | local.y << 3 | local.z << 6) as u16)
}

/// Canonical owner and axis of the bond between face neighbours `a` and `b`.
pub fn bond_key(a: IVec3, b: IVec3) -> Option<(IVec3, usize)> {
    let d = b - a;
    let axis = BOND_AXES.iter().position(|&u| u == d || u == -d)?;
    Some((if d[axis] > 0 { a } else { b }, axis))
}

impl CrackField {
    pub fn is_empty(&self) -> bool {
        self.entries == 0
    }

    /// Cells with a broken or damaged bond.
    pub fn len(&self) -> usize {
        self.entries
    }

    fn get(&self, cell: IVec3) -> CellBonds {
        let (group, index) = split(cell);
        self.groups.get(&group).and_then(|g| g.get(&index)).copied().unwrap_or_default()
    }

    fn update(&mut self, cell: IVec3, f: impl FnOnce(&mut CellBonds)) {
        let (group, index) = split(cell);
        let entries = self.groups.entry(group).or_default();
        let mut bonds = entries.get(&index).copied().unwrap_or_default();
        let existed = !bonds.is_empty();
        f(&mut bonds);
        match (existed, bonds.is_empty()) {
            (false, false) => { entries.insert(index, bonds); self.entries += 1; }
            (true, false) => { entries.insert(index, bonds); }
            (true, true) => { entries.remove(&index); self.entries -= 1; }
            (false, true) => {}
        }
        if entries.is_empty() {
            self.groups.remove(&group);
        }
    }

    /// Whether the bond from `cell` to `cell + BOND_AXES[axis]` is broken.
    pub fn is_broken(&self, cell: IVec3, axis: usize) -> bool {
        self.entries != 0 && self.get(cell).broken & (1 << axis) != 0
    }

    /// Whether the face bond between neighbours `a` and `b` is broken; non-neighbours count as broken.
    pub fn is_broken_between(&self, a: IVec3, b: IVec3) -> bool {
        bond_key(a, b).is_none_or(|(owner, axis)| self.is_broken(owner, axis))
    }

    /// Damage of an intact bond, 0..1 of its strength; broken bonds report 1.
    pub fn damage(&self, cell: IVec3, axis: usize) -> f32 {
        if self.entries == 0 { return 0.0; }
        let bonds = self.get(cell);
        if bonds.broken & (1 << axis) != 0 { 1.0 } else { bonds.damage[axis] as f32 / 255.0 }
    }

    pub fn break_bond(&mut self, cell: IVec3, axis: usize) {
        self.update(cell, |b| { b.broken |= 1 << axis; b.damage[axis] = 0; });
    }

    /// Adds `amount` (fraction of the bond's strength) of damage; breaks it at 1.
    /// Returns whether the bond is broken afterwards.
    pub fn add_damage(&mut self, cell: IVec3, axis: usize, amount: f32) -> bool {
        let total = self.damage(cell, axis) + amount.max(0.0);
        if total >= 1.0 {
            self.break_bond(cell, axis);
            return true;
        }
        // Rounded up so repeated light blows always make progress.
        let stored = ((total * 255.0).ceil() as u32).min(254) as u8;
        self.update(cell, |b| b.damage[axis] = stored);
        false
    }

    /// Forgets every bond of `cell`: its own three and the ones its -X/-Y/-Z neighbours own.
    pub fn clear_cell(&mut self, cell: IVec3) {
        if self.entries == 0 { return; }
        self.update(cell, |b| *b = CellBonds::default());
        for (axis, &unit) in BOND_AXES.iter().enumerate() {
            let owner = cell - unit;
            if self.get(owner) != CellBonds::default() {
                self.update(owner, |b| { b.broken &= !(1 << axis); b.damage[axis] = 0; });
            }
        }
    }

    /// Every entry in a stable order, for saves and determinism checks.
    pub fn export(&self) -> Vec<BondSave> {
        let mut groups: Vec<_> = self.groups.iter().collect();
        groups.sort_by_key(|(g, _)| (g.z, g.y, g.x));
        let mut out = Vec::with_capacity(self.entries);
        // determinism: ok — sorted by group key on the previous lines
        for (group, entries) in groups {
            for (&index, bonds) in entries {
                let local = IVec3::new((index & 7) as i32, (index >> 3 & 7) as i32, (index >> 6 & 7) as i32);
                out.push(BondSave { cell: ((*group << GROUP_SHIFT) + local).to_array(), broken: bonds.broken, damage: bonds.damage });
            }
        }
        out
    }

    pub fn import(&mut self, saved: &[BondSave]) {
        for entry in saved {
            let bonds = CellBonds { broken: entry.broken & 7, damage: entry.damage };
            self.update(IVec3::from_array(entry.cell), |b| *b = bonds);
        }
    }
}

/// Outcome of [`VoxelWorld::spawn_granular_from_voxels`]; every source voxel lands in exactly one bucket.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GranularRelease {
    /// Voxels launched as individual grains.
    pub grains: u32,
    /// Voxels launched inside coherent sand balls (over the per-call grain budget).
    pub batched: u32,
    /// Voxels turned into their loose product in place (no room to launch, or no granular product).
    pub in_place: u32,
    /// Source rock mass converted, kg.
    pub source_kg: f64,
}

impl GranularRelease {
    pub fn voxels(&self) -> u32 {
        self.grains + self.batched + self.in_place
    }
}

impl VoxelWorld {
    /// Sparse bond state of solid rock.
    pub fn cracks(&self) -> &CrackField {
        &self.cracks
    }

    pub fn cracks_mut(&mut self) -> &mut CrackField {
        &mut self.cracks
    }

    /// Chunk/sand balance of the pickaxe across all strikes so far.
    pub fn fracture_ledger(&self) -> FractureLedger {
        self.fracture_ledger
    }

    pub fn fracture_ledger_mut(&mut self) -> &mut FractureLedger {
        &mut self.fracture_ledger
    }

    /// Mass of one voxel of `material`, kg.
    pub fn voxel_kg(&self, material: MaterialId) -> f64 {
        self.materials.get(material).density as f64 * 1000.0 * (self.body.voxel_m() as f64).powi(3)
    }

    /// Breaks solid voxels into their loose `fracture_product` and throws it out in one step:
    /// each cell is emptied and its product launched with the given velocity (m/s). At most
    /// `max_grains` become individual grains; the rest leave as one sand ball per material,
    /// and whatever cannot be launched is left as loose matter in place. Non-solid cells are
    /// skipped. Each source voxel yields exactly one loose voxel, so mass is never created.
    pub fn spawn_granular_from_voxels(&mut self, cells: &[(IVec3, Vec3)], max_grains: usize) -> GranularRelease {
        let mut out = GranularRelease::default();
        let mut source_normals = HashMap::new();
        for &(cell, velocity) in cells {
            if source_normals.len() == max_grains { break; }
            let material = self.materials.get(self.get(cell));
            if material.state == MaterialState::Solid && self.materials.is_granular(material.fracture_product) {
                source_normals.entry(cell).or_insert_with(|| self.grain_source_normal(cell, velocity));
            }
        }
        // Per material: cell sum, velocity sum, count.
        let mut batches: BTreeMap<MaterialId, (Vec3, Vec3, u32, Vec<IVec3>)> = BTreeMap::new();
        for &(cell, velocity) in cells {
            let source = self.get(cell);
            let material = self.materials.get(source);
            if material.state != MaterialState::Solid {
                continue;
            }
            let product = material.fracture_product;
            let kg = self.voxel_kg(source);
            if !self.materials.is_granular(product) {
                if product != AIR && self.set(cell, product) {
                    out.in_place += 1;
                    out.source_kg += kg;
                }
                continue;
            }
            if !self.set(cell, AIR) {
                continue;
            }
            out.source_kg += kg;
            if (out.grains as usize) < max_grains {
                // Deterministic spread keeps neighbouring grains off identical trajectories while
                // preserving the speed, so the kick per unit mass does not depend on the spread.
                let speed = velocity.length();
                let direction = (velocity.normalize_or_zero() + (rand3(cell, 0x5a4d_0001) - Vec3::splat(0.5)) * 0.5).normalize_or_zero();
                let source_normal = source_normals.get(&cell).copied().unwrap_or_else(|| velocity.normalize_or_zero());
                self.launch_grain_with_normal(cell, product, direction * speed, source_normal);
                out.grains += 1;
            } else {
                let entry = batches.entry(product).or_insert((Vec3::ZERO, Vec3::ZERO, 0, Vec::new()));
                entry.0 += cell.as_vec3() + Vec3::splat(0.5);
                entry.1 += velocity;
                entry.2 += 1;
                entry.3.push(cell);
            }
        }
        for (product, (sum, velocity_sum, count, sources)) in batches {
            let center = sum / count as f32;
            let velocity = velocity_sum / count as f32;
            let away = velocity.normalize_or(self.up_at(center));
            let radius = self.sand_ball_radius(count);
            // The emptied cells are usually narrower than the ball; slide it out along the kick.
            let launched = (0..=(radius.ceil() as i32 + 3))
                .any(|step| self.launch_sand_ball(center + away * step as f32, product, count, velocity));
            if launched {
                out.batched += count;
            } else {
                for cell in sources {
                    // The cell was just emptied, so the write cannot collide with other matter.
                    self.set(cell, product);
                }
                out.in_place += count;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::small_world;

    #[test]
    fn bonds_are_stored_once_and_cleared_with_their_cells() {
        let mut field = CrackField::default();
        let a = IVec3::new(7, 0, -1);
        let b = a + IVec3::X;
        assert!(!field.is_broken_between(a, b));
        let (owner, axis) = bond_key(b, a).unwrap();
        field.break_bond(owner, axis);
        assert!(field.is_broken_between(a, b) && field.is_broken_between(b, a));
        assert_eq!(field.len(), 1);
        assert!(!field.add_damage(a, 1, 0.6));
        assert!(field.add_damage(a, 1, 0.6), "damage accumulates to a break");
        field.clear_cell(b);
        assert!(!field.is_broken_between(a, b), "an emptied cell forgets the bond it shared");
        assert!(field.is_broken(a, 1));
        let saved = field.export();
        let mut restored = CrackField::default();
        restored.import(&saved);
        assert_eq!(restored.export(), saved);
    }

    #[test]
    fn fractured_grain_keeps_the_source_normal_across_ticks() {
        let mut world = small_world(96);
        let origin = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 20.0)).floor().as_ivec3();
        let rock = world.materials().require("anorthosite").unwrap();
        assert!(world.set(origin, rock));
        assert!(world.set(origin - IVec3::X, rock));
        let release = world.spawn_granular_from_voxels(&[(origin, Vec3::Z * 2.0)], 1);
        assert_eq!(release.grains, 1);
        assert!(world.set(origin - IVec3::X, AIR));
        for _ in 0..3 {
            world.advance_flights();
            world.step_debris(1.0 / 30.0);
            assert_eq!(world.flights().len(), 1);
            assert_eq!(world.flights()[0].source_normal, Vec3::X);
        }
    }

    #[test]
    fn adjacent_fracture_normals_come_from_the_intact_surface() {
        let mut world = small_world(96);
        let left = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 20.0)).floor().as_ivec3();
        let right = left + IVec3::X;
        let rock = world.materials().require("anorthosite").unwrap();
        for cell in [left, right] {
            assert!(world.set(cell, rock));
        }
        let release = world.spawn_granular_from_voxels(&[(left, Vec3::Z * 2.0), (right, Vec3::Z * 2.0)], 2);
        assert_eq!(release.grains, 2);
        world.step_debris(1.0 / 30.0);
        let normals = world.flights().iter().map(|f| f.source_normal).collect::<Vec<_>>();
        assert_eq!(normals, [Vec3::NEG_X, Vec3::X]);
    }

    #[test]
    fn granular_release_conserves_every_voxel() {
        let mut world = small_world(96);
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 20.0)).floor().as_ivec3();
        let rock = world.materials().require("anorthosite").unwrap();
        let mut cells = Vec::new();
        for x in 0..6 { for y in 0..6 { for z in 0..6 {
            let p = base + IVec3::new(x, y, z);
            world.set(p, rock);
            cells.push((p, Vec3::Y * 2.0));
        } } }
        let before = world.body().ledger().mass();
        let out = world.spawn_granular_from_voxels(&cells, 50);
        assert_eq!(out.voxels(), 216);
        assert_eq!(out.grains, 50);
        let flying = world.grain_count() as u32;
        let product = world.materials().get(rock).fracture_product;
        let mut left = 0;
        for &(p, _) in &cells { left += (world.get(p) == product) as u32; }
        assert_eq!(flying + left, 216, "every voxel became exactly one loose voxel");
        let cargo: f64 = world.debris_cargo().iter().map(|c| c.mass_kg).sum();
        let grid_loss = before - world.body().ledger().mass();
        assert!((cargo - grid_loss).abs() < 1e-3 * before.max(1.0) || (cargo - grid_loss).abs() < 1.0, "cargo {cargo}, grid loss {grid_loss}");
    }
}
