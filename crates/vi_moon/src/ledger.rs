use glam::{DMat3, DVec3, IVec3, Vec3};
use serde::{Deserialize, Serialize};

use crate::MassProfile;

/// Mass that sits outside the voxel grid (backpack, hoppers, machine buffers) at one place.
/// It still belongs to the moon until it is shipped away.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cargo {
    /// World voxel coordinates.
    pub position: Vec3,
    pub mass_kg: f64,
}

/// Mass, centre-of-mass offset and inertia of everything that changed since the moon was whole.
#[derive(Clone, Copy, Debug, Default)]
pub struct Moments {
    /// Net mass change, kg.
    pub mass: f64,
    /// Σ m·x about the geometric centre, kg·m.
    pub first: DVec3,
    /// Σ m·x·xᵀ about the geometric centre, kg·m².
    pub second: DMat3,
}

/// A block of voxels whose mass differs from the intact moon.
#[derive(Clone, Copy, Debug)]
pub struct ChangedBlock {
    /// Block centre, world voxel coordinates.
    pub center: Vec3,
    /// Net mass change, kg.
    pub mass_kg: f64,
    /// Σ m·(x − centre) of the change, kg·m: its offset from the block centre.
    pub dipole: DVec3,
}

/// Saved contents of a [`MassLedger`]: totals plus (block index, kg, dipole) of touched blocks.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LedgerState {
    pub mass: f64,
    pub first: DVec3,
    pub second: [f64; 6],
    pub blocks: Vec<(u32, f64, DVec3)>,
}

/// Records every change of the voxel grid as a mass change, so the moon's gravity, centre of
/// mass and inertia can follow however it is taken apart.
///
/// Totals are exact running sums. The spatial distribution is kept per block of voxels
/// (aligned to chunks) for the gravity field: the intact moon is treated as symmetric, so only
/// the *difference* from it needs to be stored, and that stays sparse.
#[derive(Clone)]
pub struct MassLedger {
    center: DVec3,
    voxel_m: f32,
    block_shift: u32,
    blocks_per_axis: i32,
    delta: Vec<f64>,
    /// Σ m·(x − block centre) per block, voxel·kg: where inside its block the change sits.
    dipole: Vec<DVec3>,
    seen: Vec<bool>,
    touched: Vec<u32>,
    mass: f64,
    /// Σ m·x in voxel·kg.
    first: DVec3,
    /// xx, yy, zz, xy, xz, yz in voxel²·kg.
    second: [f64; 6],
    revision: u64,
}

impl MassLedger {
    /// `size_voxels` is the world edge; blocks are `1 << block_shift` voxels wide.
    pub fn new(center: Vec3, voxel_m: f32, size_voxels: i32, block_shift: u32) -> Self {
        let blocks_per_axis = (size_voxels + (1 << block_shift) - 1) >> block_shift;
        let count = (blocks_per_axis as usize).pow(3);
        Self {
            center: center.as_dvec3(),
            voxel_m,
            block_shift,
            blocks_per_axis,
            delta: vec![0.0; count],
            dipole: vec![DVec3::ZERO; count],
            seen: vec![false; count],
            touched: Vec::new(),
            mass: 0.0,
            first: DVec3::ZERO,
            second: [0.0; 6],
            revision: 0,
        }
    }

    /// The running totals without the per-block tables, for read-only copies. Blocks are not
    /// recorded in the copy, so it must not be asked for [`Self::changed_blocks`].
    pub fn totals_only(&self) -> Self {
        Self {
            blocks_per_axis: 0,
            delta: Vec::new(),
            dipole: Vec::new(),
            seen: Vec::new(),
            touched: Vec::new(),
            ..self.clone_scalars()
        }
    }

    fn clone_scalars(&self) -> Self {
        Self {
            center: self.center,
            voxel_m: self.voxel_m,
            block_shift: self.block_shift,
            blocks_per_axis: self.blocks_per_axis,
            delta: Vec::new(),
            dipole: Vec::new(),
            seen: Vec::new(),
            touched: Vec::new(),
            mass: self.mass,
            first: self.first,
            second: self.second,
            revision: self.revision,
        }
    }

    /// Running totals and the changed blocks, for a save file. The block tables are sparse
    /// in practice, so only touched blocks are stored.
    pub fn state(&self) -> LedgerState {
        LedgerState {
            mass: self.mass,
            first: self.first,
            second: self.second,
            blocks: self.touched.iter().map(|&i| (i, self.delta[i as usize], self.dipole[i as usize])).collect(),
        }
    }

    /// Replaces everything recorded so far with a saved [`Self::state`]. Blocks outside this
    /// ledger's grid (a save from a different world size) are dropped.
    pub fn restore(&mut self, state: &LedgerState) {
        self.delta.iter_mut().for_each(|d| *d = 0.0);
        self.dipole.iter_mut().for_each(|d| *d = DVec3::ZERO);
        self.seen.iter_mut().for_each(|s| *s = false);
        self.touched.clear();
        for &(index, kg, dipole) in &state.blocks {
            let i = index as usize;
            if i >= self.delta.len() || self.seen[i] {
                continue;
            }
            self.seen[i] = true;
            self.touched.push(index);
            self.delta[i] = kg;
            self.dipole[i] = dipole;
        }
        self.mass = state.mass;
        self.first = state.first;
        self.second = state.second;
        self.revision += 1;
    }

    /// Bumps whenever anything was recorded; lets consumers rebuild caches lazily.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Records a voxel changing from `old` to `new` density (g/cm³).
    #[inline]
    pub fn record(&mut self, p: IVec3, old: f32, new: f32) {
        if old == new {
            return;
        }
        let voxel = (self.voxel_m as f64).powi(3);
        self.add_mass(p.as_vec3() + Vec3::splat(0.5), MassProfile::kg(voxel, new - old));
    }

    /// Adds (or with a negative value removes) `kg` of mass at a position in voxels.
    pub fn add_mass(&mut self, position: Vec3, kg: f64) {
        if kg == 0.0 {
            return;
        }
        let p = position.as_dvec3();
        let x = p - self.center;
        self.mass += kg;
        self.first += x * kg;
        self.second[0] += kg * x.x * x.x;
        self.second[1] += kg * x.y * x.y;
        self.second[2] += kg * x.z * x.z;
        self.second[3] += kg * x.x * x.y;
        self.second[4] += kg * x.x * x.z;
        self.second[5] += kg * x.y * x.z;
        self.revision += 1;

        let b = p.floor().as_ivec3() >> self.block_shift;
        let n = self.blocks_per_axis;
        if b.cmplt(IVec3::ZERO).any() || b.cmpge(IVec3::splat(n)).any() {
            return;
        }
        let index = (b.x + b.y * n + b.z * n * n) as usize;
        if !self.seen[index] {
            self.seen[index] = true;
            self.touched.push(index as u32);
        }
        self.delta[index] += kg;
        let centre = (b.as_dvec3() + DVec3::splat(0.5)) * (1u32 << self.block_shift) as f64;
        self.dipole[index] += (p - centre) * kg;
    }

    /// Net mass change, kg.
    pub fn mass(&self) -> f64 {
        self.mass
    }

    /// Totals in SI units (metres, kilograms).
    pub fn moments(&self) -> Moments {
        let v = self.voxel_m as f64;
        let s = &self.second;
        Moments {
            mass: self.mass,
            first: self.first * v,
            second: DMat3::from_cols(
                DVec3::new(s[0], s[3], s[4]),
                DVec3::new(s[3], s[1], s[5]),
                DVec3::new(s[4], s[5], s[2]),
            ) * (v * v),
        }
    }

    /// Edge of one block, voxels.
    pub fn block_edge(&self) -> f32 {
        (1u32 << self.block_shift) as f32
    }

    /// Blocks whose mass differs from the intact moon.
    pub fn changed_blocks(&self) -> impl Iterator<Item = ChangedBlock> + '_ {
        let n = self.blocks_per_axis;
        let edge = self.block_edge();
        self.touched.iter().filter_map(move |&i| {
            let kg = self.delta[i as usize];
            if kg == 0.0 {
                return None;
            }
            let i = i as i32;
            let b = IVec3::new(i % n, (i / n) % n, i / (n * n));
            Some(ChangedBlock {
                center: (b.as_vec3() + Vec3::splat(0.5)) * edge,
                mass_kg: kg,
                dipole: self.dipole[i as usize] * self.voxel_m as f64,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ledger() -> MassLedger {
        MassLedger::new(Vec3::splat(64.0), 1.0, 128, 4)
    }

    #[test]
    fn running_sums_track_removed_mass() {
        let mut l = ledger();
        l.record(IVec3::new(100, 64, 64), 3.0, 0.0);
        let m = l.moments();
        assert!((m.mass + 3000.0).abs() < 1e-9);
        // 36.5 voxels east of the centre.
        assert!((m.first.x + 3000.0 * 36.5).abs() < 1e-6);
        assert!((m.second.x_axis.x - -3000.0 * 36.5 * 36.5).abs() < 1e-3);
        assert_eq!(l.changed_blocks().count(), 1);
        let block = l.changed_blocks().next().unwrap();
        // The block spans voxels 96..112; the change sits at 100.5, 4 voxels south-west of centre 104.
        assert!((block.dipole.x - -3000.0 * (100.5 - 104.0)).abs() < 1e-6);
        l.record(IVec3::new(100, 64, 64), 0.0, 3.0);
        assert_eq!(l.moments().mass, 0.0);
        assert_eq!(l.changed_blocks().count(), 0);
    }
}
