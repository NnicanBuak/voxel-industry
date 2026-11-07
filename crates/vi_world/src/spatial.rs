//! Uniform grid over the world box that indexes axis-aligned boxes, for cave and ore lookups.
//! Lists are stored as CSR arrays, so a lookup is two reads and a slice.

use glam::{IVec3, Vec3};

pub struct GridIndex {
    cell: f32,
    dims: i32,
    half: f32,
    starts: Vec<u32>,
    items: Vec<u32>,
}

impl GridIndex {
    /// Indexes `boxes` (minimum and maximum corners relative to the world centre) in cells of
    /// edge `cell` covering `[-half, half]` on every axis.
    pub fn build(half: f32, cell: f32, boxes: &[(Vec3, Vec3)]) -> Self {
        let dims = ((2.0 * half) / cell).ceil() as i32 + 1;
        let cells = (dims as usize).pow(3);
        let mut grid = Self { cell, dims, half, starts: Vec::new(), items: Vec::new() };
        let mut counts = vec![0u32; cells + 1];
        for &(min, max) in boxes {
            grid.for_cells(min, max, |c| counts[c + 1] += 1);
        }
        for i in 0..cells {
            counts[i + 1] += counts[i];
        }
        let mut fill = counts.clone();
        let mut items = vec![0u32; counts[cells] as usize];
        for (n, &(min, max)) in boxes.iter().enumerate() {
            grid.for_cells(min, max, |c| {
                items[fill[c] as usize] = n as u32;
                fill[c] += 1;
            });
        }
        grid.starts = counts;
        grid.items = items;
        grid
    }

    #[inline]
    fn coords(&self, p: Vec3) -> IVec3 {
        ((p + Vec3::splat(self.half)) / self.cell).floor().as_ivec3()
    }

    fn for_cells(&self, min: Vec3, max: Vec3, mut f: impl FnMut(usize)) {
        let clamp = IVec3::splat(self.dims - 1);
        let (lo, hi) = (self.coords(min).clamp(IVec3::ZERO, clamp), self.coords(max).clamp(IVec3::ZERO, clamp));
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    f((x + y * self.dims + z * self.dims * self.dims) as usize);
                }
            }
        }
    }

    /// Indices of the boxes registered in the cell holding `p`; empty outside the grid.
    #[inline]
    pub fn at(&self, p: Vec3) -> &[u32] {
        let c = self.coords(p);
        if c.cmplt(IVec3::ZERO).any() || c.cmpge(IVec3::splat(self.dims)).any() {
            return &[];
        }
        let cell = (c.x + c.y * self.dims + c.z * self.dims * self.dims) as usize;
        &self.items[self.starts[cell] as usize..self.starts[cell + 1] as usize]
    }

    /// Calls `f` with every box index registered in a cell overlapping `[min, max]`. An index
    /// may repeat across cells.
    pub fn for_each_near(&self, min: Vec3, max: Vec3, mut f: impl FnMut(u32) -> bool) -> bool {
        let mut hit = false;
        self.for_cells(min, max, |c| {
            if hit {
                return;
            }
            for &i in &self.items[self.starts[c] as usize..self.starts[c + 1] as usize] {
                if f(i) {
                    hit = true;
                    return;
                }
            }
        });
        hit
    }

    pub fn heap_bytes(&self) -> usize {
        (self.starts.len() + self.items.len()) * 4
    }
}
