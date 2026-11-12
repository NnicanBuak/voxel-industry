//! Exact source voxels, cached by region. Greedy faces avoid a planet-sized dense
//! owner grid and avoid drawing millions of coplanar voxel faces separately.
use glam::{DVec3, IVec3, Vec3};
use rayon::prelude::*;
use vi_core::{MaterialState, AIR};
use vi_world::{Chunk, VoxelWorld};

use super::physics::{Moments, Plan};
use super::Mesh;

pub struct VoxelSource {
    pub bound: i32,
    lo: IVec3,
    side: i32,
    chunks: Vec<Chunk>,
}

impl VoxelSource {
    pub fn new(world: &VoxelWorld) -> Self {
        let bound = world.generator().outer_bound().ceil() as i32 + 1;
        let lo = (world.center().floor().as_ivec3() - IVec3::splat(bound)).div_euclid(IVec3::splat(32));
        let hi = (world.center().ceil().as_ivec3() + IVec3::splat(bound)).div_euclid(IVec3::splat(32));
        let side = (hi - lo).max_element() + 1;
        let chunks = (0..side.pow(3)).into_par_iter().map(|i| {
            let c = lo + IVec3::new(i % side, i / side % side, i / (side * side));
            let Some(index) = world.chunk_index(c) else { return Chunk::Uniform(AIR) };
            match world.chunk(index) {
                Chunk::Procedural | Chunk::Coarse(_) => world.generator().generate_chunk(c),
                other => other.clone(),
            }
        }).collect();
        Self { bound, lo, side, chunks }
    }

    fn chunk(&self, c: IVec3) -> Option<&Chunk> {
        let p = c - self.lo;
        if p.cmpge(IVec3::ZERO).all() && p.cmplt(IVec3::splat(self.side)).all() {
            Some(&self.chunks[(p.x + self.side * (p.y + self.side * p.z)) as usize])
        } else { None }
    }

    pub fn get(&self, p: IVec3) -> u8 {
        self.chunk(p.div_euclid(IVec3::splat(32)))
            .and_then(|c| c.get(p.x & 31, p.y & 31, p.z & 31)).unwrap_or(AIR)
    }
}

struct Quad { center: Vec3, u: Vec3, v: Vec3, key: u16 }
struct Region { moments: Vec<Moments>, sand: Vec<(u8, Moments)>, faces: Vec<Quad>, fracture_j: f64 }

pub struct Geometry {
    pub moments: Vec<Moments>,
    pub sand: Vec<(u8, Moments)>,
    pub meshes: Vec<Mesh>,
    pub voxels: u64,
    pub fracture_j: f64,
}

pub fn build(world: &VoxelWorld, source: &VoxelSource, plan: &Plan) -> Geometry {
    let mut granular = [false; 256];
    let mut mass = [0.0; 256];
    let cheese = world.materials().require("cheese").unwrap();
    let voxel_m = world.body().voxel_m() as f64;
    for id in 1..world.materials().len() {
        let m = world.materials().get(id as u8);
        granular[id] = m.state == MaterialState::Granular;
        mass[id] = m.density as f64 * 1000.0 * voxel_m.powi(3);
    }
    let key = |p: IVec3, mat: u8| -> u16 {
        if mat == AIR { return 0; }
        let owner = if granular[mat as usize] { 255 }
            else if mat == cheese { 0 } else { plan.owner(p.as_vec3() + Vec3::splat(0.5) - world.center()) };
        ((owner as u16) << 8) | mat as u16
    };
    let same_region = |c: IVec3, owner: u16| -> bool {
        let Some(Chunk::Uniform(mat)) = source.chunk(c) else { return false };
        if *mat == AIR || granular[*mat as usize] { return false; }
        if *mat == cheese { return owner == 0; }
        let center = (c * 32).as_vec3() + Vec3::splat(16.0) - world.center();
        plan.uniform_owner(center, 16.0) == Some(owner as usize)
    };
    let regions: Vec<Region> = (0..source.chunks.len()).into_par_iter().map(|i| {
        let i = i as i32;
        let c = source.lo + IVec3::new(i % source.side, i / source.side % source.side, i / (source.side * source.side));
        let origin = c * 32;
        let mut out = Region { moments: vec![Moments::default(); plan.pieces], sand: Vec::new(), faces: Vec::new(), fracture_j: 0.0 };
        if let Some(Chunk::Uniform(mat)) = source.chunk(c) {
            if *mat == AIR { return out; }
            if granular[*mat as usize] {
                let mut moments = Moments::default();
                moments.add_box((origin.as_vec3() + Vec3::splat(16.0) - world.center()).as_dvec3() * voxel_m,
                    DVec3::splat(16.0 * voxel_m), mass[*mat as usize] * 32768.0, 32768);
                out.sand.push((*mat, moments));
                return out;
            }
            let k = key(origin, *mat);
            if !granular[*mat as usize] && same_region(c, k >> 8)
                && vi_world::FACE_NEIGHBORS.iter().all(|n| same_region(c + *n, k >> 8)) {
                out.moments[(k >> 8) as usize].add_box(
                    (origin.as_vec3() + Vec3::splat(16.0) - world.center()).as_dvec3() * voxel_m,
                    DVec3::splat(16.0 * voxel_m), mass[*mat as usize] * 32768.0, 32768);
                return out;
            }
        }
        const SIDE: usize = 34;
        let index = |p: IVec3| ((p.x + 1) + 34 * ((p.y + 1) + 34 * (p.z + 1))) as usize;
        let mut labels = vec![0u16; SIDE.pow(3)];
        for z in -1..=32 { for y in -1..=32 { for x in -1..=32 {
            let p = IVec3::new(x, y, z);
            labels[index(p)] = key(origin + p, source.get(origin + p));
        } } }
        // Integrate exact voxel mass and second moments by material/owner runs.
        for z in 0..32 { for y in 0..32 {
            let mut x = 0;
            while x < 32 {
                let k = labels[index(IVec3::new(x, y, z))];
                let mut end = x + 1;
                while end < 32 && labels[index(IVec3::new(end, y, z))] == k { end += 1; }
                let mat = (k & 255) as usize;
                if mat != 0 {
                    let n = (end - x) as u64;
                    let center = (origin.as_vec3() + Vec3::new((x + end) as f32 * 0.5, y as f32 + 0.5, z as f32 + 0.5)
                        - world.center()).as_dvec3() * voxel_m;
                    let half = DVec3::new(n as f64 * 0.5, 0.5, 0.5) * voxel_m;
                    if granular[mat] {
                        let slot = if let Some(slot) = out.sand.iter().position(|(id, _)| *id == mat as u8) { slot }
                            else { out.sand.push((mat as u8, Moments::default())); out.sand.len() - 1 };
                        out.sand[slot].1.add_box(center, half, mass[mat] * n as f64, n);
                    } else { out.moments[(k >> 8) as usize].add_box(center, half, mass[mat] * n as f64, n); }
                }
                x = end;
            }
        } }
        for axis in 0..3 { for sign in [-1, 1] { for depth in 0..32 {
            let ua = (axis + 1) % 3;
            let va = (axis + 2) % 3;
            let mut mask = [0u16; 1024];
            for v in 0..32 { for u in 0..32 {
                let mut p = IVec3::ZERO; p[axis] = depth; p[ua] = u; p[va] = v;
                let k = labels[index(p)];
                if k == 0 || k >> 8 == 255 { continue; }
                let mut n = IVec3::ZERO; n[axis] = sign;
                let neighbor = labels[index(p + n)];
                if neighbor != 0 && neighbor >> 8 == k >> 8 { continue; }
                if neighbor != 0 {
                    let material = world.materials().get((k & 255) as u8);
                    let other = world.materials().get((neighbor & 255) as u8);
                    if neighbor >> 8 == 255 {
                        // Detaching the granular blanket also consumes cohesion work.
                        out.fracture_j += other.cohesion as f64 * super::physics::FRACTURE_J_M2 * voxel_m.powi(2);
                    } else if (k >> 8) < (neighbor >> 8) {
                        // Count each newly broken interface once, including separation
                        // of the intact cheese core from surrounding rock.
                        out.fracture_j += material.hardness.min(other.hardness) as f64
                            * super::physics::FRACTURE_J_M2 * voxel_m.powi(2);
                    }
                }
                mask[(u + v * 32) as usize] = k;
            } }
            for v in 0..32 { let mut u = 0; while u < 32 {
                let k = mask[(u + v * 32) as usize];
                if k == 0 { u += 1; continue; }
                let mut width = 1;
                while u + width < 32 && mask[(u + width + v * 32) as usize] == k { width += 1; }
                let mut height = 1;
                while v + height < 32 && (0..width).all(|du| mask[(u + du + (v + height) * 32) as usize] == k) { height += 1; }
                for dv in 0..height { for du in 0..width { mask[(u + du + (v + dv) * 32) as usize] = 0; } }
                let mut center = origin.as_vec3() - world.center();
                center[axis] += depth as f32 + 0.5 + sign as f32 * 0.5;
                center[ua] += u as f32 + width as f32 * 0.5;
                center[va] += v as f32 + height as f32 * 0.5;
                let mut a = Vec3::ZERO; a[ua] = width as f32 * 0.5 * sign as f32;
                let mut b = Vec3::ZERO; b[va] = height as f32 * 0.5;
                out.faces.push(Quad { center, u: a, v: b, key: k });
                u += width;
            } }
        } } }
        out
    }).collect();
    let mut result = Geometry { moments: vec![Moments::default(); plan.pieces], sand: Vec::new(),
        meshes: (0..plan.pieces).map(|_| Mesh::default()).collect(), voxels: 0, fracture_j: 0.0 };
    for region in regions {
        result.fracture_j += region.fracture_j;
        for (i, m) in region.moments.into_iter().enumerate() { result.voxels += m.voxels; result.moments[i].merge(m); }
        for (_, m) in &region.sand { result.voxels += m.voxels; }
        result.sand.extend(region.sand);
        for q in region.faces {
            let owner = (q.key >> 8) as usize;
            let color = world.materials().get((q.key & 255) as u8).color;
            result.meshes[owner].quad(q.center, q.u, q.v, color);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_world::test_util::{load_config, load_materials};

    #[test]
    fn exact_voxels_and_protected_cheese_are_not_lost_to_meshing_or_partition() {
        let (mut world, _) = VoxelWorld::generate(&load_config(32), load_materials()).unwrap();
        let source = VoxelSource::new(&world);
        for z in 0..source.side { for y in 0..source.side { for x in 0..source.side {
            let c = source.lo + IVec3::new(x, y, z);
            if let Some(i) = world.chunk_index(c) { world.put_chunk(i, Chunk::Uniform(AIR)); }
        } } }
        let center = world.center().as_ivec3();
        let cheese = world.materials().require("cheese").unwrap();
        let stone = world.materials().require("basalt").unwrap();
        let sand = world.materials().require("regolith").unwrap();
        for x in -10..10 { world.set_quiet(center + IVec3::new(x, 0, 0), cheese); }
        for x in 0..7 { world.set_quiet(center + IVec3::new(x, 5, 0), stone); }
        for x in 0..9 { world.set_quiet(center + IVec3::new(x, 8, 0), sand); }
        world.set_quiet(center + IVec3::Y, stone);
        world.set_quiet(center + IVec3::Y * 2, sand);
        let source = VoxelSource::new(&world);
        let plan = Plan::new(&world, &source);
        let geometry = build(&world, &source, &plan);
        assert_eq!(geometry.voxels, 38);
        assert_eq!(geometry.moments[0].voxels, 20);
        assert_eq!(geometry.moments.iter().map(|m| m.voxels).sum::<u64>(), 28);
        assert_eq!(geometry.sand.iter().map(|(_, m)| m.voxels).sum::<u64>(), 10);
        let mass = geometry.moments.iter().map(|m| m.mass).sum::<f64>()
            + geometry.sand.iter().map(|(_, m)| m.mass).sum::<f64>();
        assert!((mass - (20.0 * 11.0 + 8.0 * 3.1 + 10.0 * 1.5)).abs() < 1e-4);
        // One cheese/stone face and one cohesive sand/stone face, each charged once.
        assert!((geometry.fracture_j - (3.5 + 0.35) * 500.0 * 0.01).abs() < 1e-4);
        assert!(!geometry.meshes[0].positions.is_empty());
    }
}
