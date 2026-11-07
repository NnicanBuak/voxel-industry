//! Surface generation is independent of storage, simulation and GPU workgroup sizes.
//! A render region is 32³ world voxels. Unresident terrain uses an 8-voxel silhouette;
//! boundaries adjoining finer regions are sampled at the finer resolution on both sides.
use std::collections::HashSet;

use bytemuck::{Pod, Zeroable};
use glam::IVec3;
use vi_core::{MaterialId, AIR};
use vi_world::{Chunk, World, CHUNK_SIZE, FACE_NEIGHBORS};
use vi_world::chunk::brick_index;

pub const PROXY_STEP: i32 = 8;

/// 12 bytes, including the region slot. Geometry uses world-voxel coordinates in 0..31.
/// word0: xyz 5 bits each, width-1/height-1 5 bits each, direction 3, material low 4.
/// word1: material high 4, log2(shading cell size) 3; bits 7..31 reserved, always zero.
/// Positive planes add ONE to the stored normal coordinate, including coarse cells.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PackedFace {
    pub word0: u32,
    pub word1: u32,
    pub region: u32,
}

impl PackedFace {
    pub fn new(base: IVec3, width: u32, height: u32, direction: u32, material: MaterialId, step: i32) -> Self {
        assert!(base.cmpge(IVec3::ZERO).all() && base.cmplt(IVec3::splat(32)).all());
        assert!((1..=32).contains(&width) && (1..=32).contains(&height) && direction < 6);
        assert!(step > 0 && (step as u32).is_power_of_two() && step <= 32);
        Self {
            word0: base.x as u32 | (base.y as u32) << 5 | (base.z as u32) << 10
                | (width - 1) << 15 | (height - 1) << 20 | direction << 25
                | (material as u32 & 15) << 28,
            word1: (material as u32 >> 4) | (step.ilog2() << 4),
            region: 0,
        }
    }

    #[cfg(test)]
    pub fn decode(self) -> (IVec3, u32, u32, u32, MaterialId, i32) {
        (IVec3::new((self.word0 & 31) as i32, ((self.word0 >> 5) & 31) as i32, ((self.word0 >> 10) & 31) as i32),
         ((self.word0 >> 15) & 31) + 1, ((self.word0 >> 20) & 31) + 1,
         (self.word0 >> 25) & 7, ((self.word0 >> 28) | ((self.word1 & 15) << 4)) as u8,
         1 << ((self.word1 >> 4) & 7))
    }
}

pub struct SurfaceSampler<'a> {
    world: &'a World,
    opaque: [bool; 256],
    hidden: HashSet<IVec3>,
    height_range: (f32, f32),
}

impl<'a> SurfaceSampler<'a> {
    pub fn new(world: &'a World) -> Self {
        let mut opaque = [false; 256];
        for m in world.materials().iter() { opaque[m.id as usize] = m.id != AIR && !m.invisible; }
        Self {
            world, opaque,
            hidden: world.flights().iter().take(131_072).filter(|f| f.hides_destination).map(|f| f.destination()).collect(),
            height_range: world.generator().height_range_global(),
        }
    }

    pub fn step(&self, index: usize) -> i32 {
        match self.world.chunk(index) {
            Chunk::Uniform(_) | Chunk::Bricked(_) => 1,
            Chunk::Procedural | Chunk::Coarse(_) => PROXY_STEP,
        }
    }

    pub fn at(&self, p: IVec3) -> MaterialId {
        if !self.world.in_bounds(p) || self.hidden.contains(&p) { return AIR; }
        let coord = World::chunk_of(p);
        let index = self.world.chunk_index(coord).expect("checked bounds");
        let local = p & IVec3::splat(31);
        let m = match self.world.chunk(index) {
            Chunk::Uniform(m) => *m,
            Chunk::Bricked(_) => self.world.chunk(index).get(local.x, local.y, local.z).unwrap(),
            Chunk::Coarse(data) => data[brick_index(local.x, local.y, local.z)],
            Chunk::Procedural => {
                // Preserve the height-map silhouette, but evaluate the generator inside the
                // core so its deterministic cavities remain air in the eight-voxel proxy.
                let q = p.div_euclid(IVec3::splat(PROXY_STEP)) * PROXY_STEP + IVec3::splat(PROXY_STEP / 2);
                let generator = self.world.generator();
                let delta = q.as_vec3() - self.world.center();
                let radius = delta.length();
                let core_radius = generator.core_cave_parameters().0;
                if generator.surface_cave_air(delta) { AIR }
                else if radius / generator.radius() < core_radius { generator.voxel(q) }
                else if radius > self.height_range.1 { AIR }
                else if radius < self.height_range.0 || radius < generator.surface_radius(delta) {
                    generator.surface_material()
                } else { AIR }
            }
        };
        if self.opaque[m as usize] { m } else { AIR }
    }
}

struct Boundary {
    step: i32,
    mask: Vec<MaterialId>,
}

/// Owned, bounded meshing input. Workers never hold or mutate the live world.
pub struct MeshSnapshot {
    pub index: usize,
    step: i32,
    n: usize,
    voxels: Vec<MaterialId>,
    columns: Vec<(usize, usize)>,
    boundaries: [Option<Boundary>; 6],
}

pub struct RegionMesh {
    pub index: usize,
    pub faces: Vec<PackedFace>,
    /// Unit surface area of the represented geometry, before greedy merging.
    pub unit_faces: u64,
}

impl MeshSnapshot {
    pub fn capture(sampler: &SurfaceSampler<'_>, index: usize) -> Self {
        let world = sampler.world;
        let coord = world.chunk_coord(index);
        let origin = coord * CHUNK_SIZE;
        let step = sampler.step(index);
        let n = (CHUNK_SIZE / step) as usize;
        let stride = n + 2;
        let mut voxels = vec![AIR; stride.pow(3)];
        let mut columns = vec![(n, 0); n * n];
        for z in 0..stride {
            for y in 0..stride {
                for x in 0..stride {
                    let p = IVec3::new(x as i32 - 1, y as i32 - 1, z as i32 - 1);
                    let m = sampler.at(origin + p * step);
                    voxels[x + y * stride + z * stride * stride] = m;
                    if m != AIR && x > 0 && y > 0 && z > 0 && x <= n && y <= n && z <= n {
                        let range = &mut columns[x - 1 + (z - 1) * n];
                        range.0 = range.0.min(y - 1);
                        range.1 = range.1.max(y);
                    }
                }
            }
        }
        let boundaries = std::array::from_fn(|direction| {
            let offset = FACE_NEIGHBORS[direction];
            let neighbour = world.chunk_index(coord + offset)?;
            let fine = sampler.step(neighbour);
            if fine >= step { return None; }
            let axis = direction / 2;
            let ua = (axis + 1) % 3;
            let va = (axis + 2) % 3;
            let edge = (CHUNK_SIZE / fine) as usize;
            let mut mask = vec![AIR; edge * edge];
            for v in 0..edge {
                for u in 0..edge {
                    let mut local = IVec3::ZERO;
                    local[axis] = if direction % 2 == 0 { CHUNK_SIZE - 1 } else { 0 };
                    local[ua] = u as i32 * fine;
                    local[va] = v as i32 * fine;
                    let p = origin + local;
                    let m = sampler.at(p);
                    if m != AIR && sampler.at(p + offset) == AIR { mask[u + v * edge] = m; }
                }
            }
            Some(Boundary { step: fine, mask })
        });
        Self { index, step, n, voxels, columns, boundaries }
    }

    fn at(&self, p: IVec3) -> MaterialId {
        let s = self.n + 2;
        let q = p + IVec3::ONE;
        self.voxels[q.x as usize + q.y as usize * s + q.z as usize * s * s]
    }

    pub fn mesh(mut self) -> RegionMesh {
        let mut result = RegionMesh { index: self.index, faces: Vec::new(), unit_faces: 0 };
        let n = self.n;
        let mut mask = vec![AIR; n * n];
        for direction in 0..6 {
            let axis = direction / 2;
            let ua = (axis + 1) % 3;
            let va = (axis + 2) % 3;
            let positive = direction % 2 == 0;
            for layer in 0..n {
                let boundary = if positive { layer + 1 == n } else { layer == 0 };
                if boundary {
                    if let Some(mut b) = self.boundaries[direction].take() {
                        let plane = if positive { 31 } else { 0 };
                        greedy(&mut b.mask, (32 / b.step) as usize, b.step, plane, direction, self.step, &mut result);
                        continue;
                    }
                }
                mask.fill(AIR);
                for v in 0..n {
                    for u in 0..n {
                        let mut p = IVec3::ZERO;
                        p[axis] = layer as i32;
                        p[ua] = u as i32;
                        p[va] = v as i32;
                        let (lo, hi) = self.columns[p.x as usize + p.z as usize * n];
                        if (p.y as usize) < lo || p.y as usize >= hi { continue; }
                        let m = self.at(p);
                        if m != AIR && self.at(p + FACE_NEIGHBORS[direction]) == AIR { mask[u + v * n] = m; }
                    }
                }
                let plane = layer as i32 * self.step + if positive { self.step - 1 } else { 0 };
                greedy(&mut mask, n, self.step, plane, direction, self.step, &mut result);
            }
        }
        result
    }
}

fn greedy(mask: &mut [MaterialId], n: usize, sample_step: i32, plane: i32, direction: usize, shading_step: i32, out: &mut RegionMesh) {
    let axis = direction / 2;
    let ua = (axis + 1) % 3;
    let va = (axis + 2) % 3;
    for v in 0..n {
        let mut u = 0;
        while u < n {
            let material = mask[u + v * n];
            if material == AIR { u += 1; continue; }
            let mut width = 1;
            while u + width < n && mask[u + width + v * n] == material { width += 1; }
            let mut height = 1;
            while v + height < n && (0..width).all(|x| mask[u + x + (v + height) * n] == material) { height += 1; }
            for y in v..v + height { mask[u + y * n..u + width + y * n].fill(AIR); }
            let mut base = IVec3::ZERO;
            base[axis] = plane;
            base[ua] = u as i32 * sample_step;
            base[va] = v as i32 * sample_step;
            let w = width as u32 * sample_step as u32;
            let h = height as u32 * sample_step as u32;
            out.faces.push(PackedFace::new(base, w, h, direction as u32, material, shading_step));
            out.unit_faces += w as u64 * h as u64;
            u += width;
        }
    }
}

/// Conservative candidates for the shared coarse silhouette. The radial bounds only skip
/// boxes that cannot contain a sampled surface, including one-cell halo on every side.
pub fn initial_regions(world: &World) -> HashSet<usize> {
    let (inner, outer) = world.generator().height_range_global();
    let pad = (CHUNK_SIZE + PROXY_STEP * 2) as f32 * 3f32.sqrt();
    let inner = (inner - pad).max(0.0);
    let outer = outer + pad;
    let center = world.center();
    let lo = ((center - glam::Vec3::splat(outer)) / 32.0).floor().as_ivec3().max(IVec3::ZERO);
    let hi = ((center + glam::Vec3::splat(outer)) / 32.0).ceil().as_ivec3().min(IVec3::splat(world.dims()));
    let mut regions = HashSet::new();
    for z in lo.z..hi.z {
        for y in lo.y..hi.y {
            for x in lo.x..hi.x {
                let c = IVec3::new(x, y, z);
                let mid = (c * 32).as_vec3() + glam::Vec3::splat(16.0) - center;
                let near = (mid.abs() - glam::Vec3::splat(16.0)).max(glam::Vec3::ZERO).length_squared();
                let far = (mid.abs() + glam::Vec3::splat(16.0)).length_squared();
                if near <= outer * outer && far >= inner * inner {
                    regions.insert(world.chunk_index(c).expect("bounded candidate"));
                }
            }
        }
    }
    for (i, _) in world.resident_chunks() { add_neighbours(world, i, &mut regions); }
    regions
}

pub fn add_neighbours(world: &World, index: usize, regions: &mut HashSet<usize>) {
    regions.insert(index);
    let coord = world.chunk_coord(index);
    for offset in FACE_NEIGHBORS {
        if let Some(i) = world.chunk_index(coord + offset) { regions.insert(i); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_pair() -> (World, IVec3, usize, usize, MaterialId) {
        let mut world = vi_world::test_util::small_world(64);
        let c = World::chunk_of(world.center().as_ivec3() + IVec3::Y * 160);
        let a = world.chunk_index(c).unwrap();
        let b = world.chunk_index(c + IVec3::X).unwrap();
        let m = world.materials().require("basalt").unwrap();
        world.put_chunk(a, Chunk::Uniform(AIR));
        world.put_chunk(b, Chunk::Uniform(AIR));
        (world, c * 32, a, b, m)
    }

    #[test]
    fn packed_faces_round_trip_all_directions_materials_and_extremes() {
        assert_eq!(std::mem::size_of::<PackedFace>(), 12);
        for d in 0..6 { for m in 0..=255 { for (p,w,h) in [(IVec3::ZERO,1,32), (IVec3::splat(31),32,1)] {
            let f = PackedFace::new(p,w,h,d,m,8);
            assert_eq!(f.decode(), (p,w,h,d,m,8));
            assert_eq!(f.word1 >> 7, 0);
        } } }
    }

    #[test]
    fn solid_region_is_six_quads_and_shared_boundary_has_no_faces() {
        let (mut world, _, a, b, m) = empty_pair();
        world.put_chunk(a, Chunk::Uniform(m));
        let mesh = MeshSnapshot::capture(&SurfaceSampler::new(&world), a).mesh();
        assert_eq!(mesh.faces.len(), 6);
        assert_eq!(mesh.unit_faces, 6 * 32 * 32);
        world.put_chunk(b, Chunk::Uniform(m));
        let sampler = SurfaceSampler::new(&world);
        let am = MeshSnapshot::capture(&sampler, a).mesh();
        let bm = MeshSnapshot::capture(&sampler, b).mesh();
        assert_eq!(am.faces.len(), 5);
        assert_eq!(bm.faces.len(), 5);
        assert!(am.faces.iter().all(|f| f.decode().3 != 0));
        assert!(bm.faces.iter().all(|f| f.decode().3 != 1));
    }

    #[test]
    fn material_seams_and_deleted_column_extrema_remain_correct() {
        let (mut world, origin, a, _, m) = empty_pair();
        let other = world.materials().require("regolith").unwrap();
        world.set(origin + IVec3::new(4,4,4), m);
        world.set(origin + IVec3::new(4,5,4), other);
        let mesh = MeshSnapshot::capture(&SurfaceSampler::new(&world), a).mesh();
        assert_eq!(mesh.unit_faces, 10);
        assert_eq!(mesh.faces.len(), 10);
        world.set(origin + IVec3::new(4,5,4), AIR);
        let mesh = MeshSnapshot::capture(&SurfaceSampler::new(&world), a).mesh();
        assert_eq!(mesh.faces.len(), 6);
        assert_eq!(mesh.unit_faces, 6);
        assert!(mesh.faces.iter().all(|f| f.decode().4 == m));
    }

    #[test]
    fn coarse_fine_boundary_is_subdivided_without_internal_faces_or_gaps() {
        let (mut world, origin, a, b, m) = empty_pair();
        world.put_chunk(a, Chunk::Coarse(Box::new([m; 64])));
        for y in 0..32 { for z in 0..32 {
            if (y + z) % 2 == 0 { world.set(origin + IVec3::new(32,y,z), m); }
        } }
        let sampler = SurfaceSampler::new(&world);
        let am = MeshSnapshot::capture(&sampler, a).mesh();
        let bm = MeshSnapshot::capture(&sampler, b).mesh();
        let seam_area: u32 = am.faces.iter().filter_map(|&f| {
            let (p,w,h,d,_,_) = f.decode();
            (d == 0 && p.x == 31).then_some(w*h)
        }).sum();
        assert_eq!(seam_area, 512);
        assert!(bm.faces.iter().all(|&f| { let (p,_,_,d,_,_) = f.decode(); !(d == 1 && p.x == 0) }));
    }

    #[test]
    fn greedy_surface_matches_independent_unit_face_enumeration() {
        let (mut world, origin, a, _, m) = empty_pair();
        let other = world.materials().require("regolith").unwrap();
        for z in 0..12 { for y in 0..12 { for x in 0..12 {
            let h = vi_core::noise::hash3(IVec3::new(x,y,z), 1984);
            if h % 4 != 0 { world.set(origin + IVec3::new(x,y,z), if h % 3 == 0 { other } else { m }); }
        } } }
        let sampler = SurfaceSampler::new(&world);
        let mesh = MeshSnapshot::capture(&sampler, a).mesh();
        let mut actual = HashSet::new();
        for f in mesh.faces {
            let (p,w,h,d,m,_) = f.decode();
            let axis = d as usize / 2;
            for v in 0..h { for u in 0..w {
                let mut q = p;
                q[(axis+1)%3] += u as i32; q[(axis+2)%3] += v as i32;
                assert!(actual.insert((q,d,m)), "duplicate unit face");
            } }
        }
        let mut expected = HashSet::new();
        for z in 0..32 { for y in 0..32 { for x in 0..32 {
            let p = IVec3::new(x,y,z);
            let m = world.get(origin+p);
            if m != AIR { for (d,offset) in FACE_NEIGHBORS.iter().enumerate() {
                if world.get(origin+p+offset) == AIR { expected.insert((p,d as u32,m)); }
            } }
        } } }
        assert_eq!(actual, expected);
    }
}
