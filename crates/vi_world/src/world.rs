use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use glam::{IVec3, Vec3};
use rayon::prelude::*;
use vi_core::config::WorldConfig;
use vi_core::{MaterialId, MaterialRegistry, AIR};
use vi_moon::{BodyParams, MassProfile, MoonBody};

use crate::chunk::{brick_index, Chunk, CHUNK_BITS, CHUNK_SIZE};
use crate::generator::{ChunkClass, Generator};

/// Six face-neighbour offsets.
pub const FACE_NEIGHBORS: [IVec3; 6] = [
    IVec3::new(1, 0, 0),
    IVec3::new(-1, 0, 0),
    IVec3::new(0, 1, 0),
    IVec3::new(0, -1, 0),
    IVec3::new(0, 0, 1),
    IVec3::new(0, 0, -1),
];

/// Ledger blocks are two chunks wide: mass moved inside a chunk never changes the field.
const MASS_BLOCK_SHIFT: u32 = CHUNK_BITS as u32 + 1;
/// Directions sampled to measure the intact moon's radial density.
const PROFILE_DIRECTIONS: usize = 192;

/// Startup statistics.
#[derive(Clone, Debug, Default)]
pub struct GenStats {
    pub seconds: f32,
    pub uniform_chunks: usize,
    pub procedural_chunks: usize,
    pub surface_chunks: usize,
    pub heap_bytes: usize,
}

/// The voxel world: a cube of chunks containing the moon.
///
/// Change tracking is two-fold: per-chunk dirty brick masks for the renderer and a wake list
/// for the granular simulation. Both are filled by [`World::set`]; consumers drain them.
pub struct World {
    materials: Arc<MaterialRegistry>,
    generator: Arc<Generator>,
    dims: i32,
    chunks: Vec<Chunk>,
    dirty_bricks: Vec<u64>,
    dirty_list: Vec<u32>,
    wake_flags: Vec<bool>,
    wake_list: Vec<u32>,
    /// Density by material id, g/cm³, for the mass ledger.
    densities: [f32; 256],
    body: MoonBody,
}

impl World {
    /// Generates the moon. Surface chunks are materialized in parallel; buried heterogeneous
    /// chunks stay procedural.
    pub fn generate(cfg: &WorldConfig, materials: Arc<MaterialRegistry>) -> Result<(Self, GenStats)> {
        let started = Instant::now();
        let generator = Arc::new(Generator::new(cfg, &materials)?);
        let dims = generator.dims_chunks() as i32;
        let count = (dims * dims * dims) as usize;

        let chunks: Vec<Chunk> = (0..count)
            .into_par_iter()
            .map(|i| {
                let coord = Self::coord_of(dims, i);
                match generator.classify_chunk(coord) {
                    ChunkClass::Uniform(m) => Chunk::Uniform(m),
                    ChunkClass::Procedural => Chunk::Procedural,
                    ChunkClass::Surface => generator.generate_chunk(coord),
                }
            })
            .collect();

        let mut stats = GenStats { seconds: started.elapsed().as_secs_f32(), ..Default::default() };
        for chunk in &chunks {
            match chunk {
                Chunk::Uniform(_) => stats.uniform_chunks += 1,
                Chunk::Procedural => stats.procedural_chunks += 1,
                Chunk::Bricked(_) => stats.surface_chunks += 1,
            }
            stats.heap_bytes += chunk.heap_bytes();
        }

        let mut densities = [0.0; 256];
        for m in materials.iter() {
            densities[m.id as usize] = m.density;
        }
        let profile = measure_profile(&generator, &materials, cfg.voxel_size_m);
        let body = MoonBody::new(BodyParams {
            profile,
            config: &cfg.physics,
            center: generator.center(),
            voxel_m: cfg.voxel_size_m,
            mean_radius: generator.radius(),
            size_voxels: dims * CHUNK_SIZE,
            block_shift: MASS_BLOCK_SHIFT,
            earth_dir: Vec3::X,
            sun_dir: Vec3::Y,
        });

        let world = Self {
            materials,
            generator,
            dims,
            dirty_bricks: vec![0; count],
            dirty_list: Vec::new(),
            wake_flags: vec![false; count],
            wake_list: Vec::new(),
            chunks,
            densities,
            body,
        };
        Ok((world, stats))
    }

    pub fn materials(&self) -> &Arc<MaterialRegistry> {
        &self.materials
    }

    pub fn generator(&self) -> &Arc<Generator> {
        &self.generator
    }

    /// Chunks per axis.
    pub fn dims(&self) -> i32 {
        self.dims
    }

    /// Voxels per axis.
    pub fn size_voxels(&self) -> i32 {
        self.dims * CHUNK_SIZE
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Moon centre, world voxel coordinates.
    pub fn center(&self) -> Vec3 {
        self.generator.center()
    }

    /// Mean surface radius, voxels.
    pub fn radius(&self) -> f32 {
        self.generator.radius()
    }

    /// The moon as a physical body: mass ledger, gravity field, spin.
    pub fn body(&self) -> &MoonBody {
        &self.body
    }

    pub fn body_mut(&mut self) -> &mut MoonBody {
        &mut self.body
    }

    /// Unit vector against local gravity. Radial while the moon is intact; it leans towards
    /// the heavy side once mining is uneven and follows artificial gravity generators.
    pub fn up_at(&self, p: Vec3) -> Vec3 {
        self.body.up_at(p)
    }

    /// Local gravity at `p`: direction things fall and strength in m/s².
    pub fn gravity_at(&self, p: Vec3) -> Vec3 {
        self.body.gravity_at(p)
    }

    #[inline]
    fn coord_of(dims: i32, index: usize) -> IVec3 {
        let i = index as i32;
        IVec3::new(i % dims, (i / dims) % dims, i / (dims * dims))
    }

    /// Chunk coordinate for a linear chunk index.
    #[inline]
    pub fn chunk_coord(&self, index: usize) -> IVec3 {
        Self::coord_of(self.dims, index)
    }

    /// Linear index for a chunk coordinate, `None` outside the world.
    #[inline]
    pub fn chunk_index(&self, c: IVec3) -> Option<usize> {
        let d = self.dims;
        if c.x < 0 || c.y < 0 || c.z < 0 || c.x >= d || c.y >= d || c.z >= d {
            return None;
        }
        Some((c.x + c.y * d + c.z * d * d) as usize)
    }

    #[inline]
    pub fn chunk_of(p: IVec3) -> IVec3 {
        IVec3::new(p.x >> CHUNK_BITS, p.y >> CHUNK_BITS, p.z >> CHUNK_BITS)
    }

    #[inline]
    pub fn in_bounds(&self, p: IVec3) -> bool {
        let s = self.size_voxels();
        p.x >= 0 && p.y >= 0 && p.z >= 0 && p.x < s && p.y < s && p.z < s
    }

    pub fn chunk(&self, index: usize) -> &Chunk {
        &self.chunks[index]
    }

    /// Reads a voxel; outside the world is air, procedural chunks are evaluated on the fly.
    #[inline]
    pub fn get(&self, p: IVec3) -> MaterialId {
        if !self.in_bounds(p) {
            return AIR;
        }
        let c = Self::chunk_of(p);
        let index = (c.x + c.y * self.dims + c.z * self.dims * self.dims) as usize;
        let m = CHUNK_SIZE - 1;
        match self.chunks[index].get(p.x & m, p.y & m, p.z & m) {
            Some(v) => v,
            None => self.generator.voxel(p),
        }
    }

    /// Writes a voxel. Records render dirtiness, wakes the simulation around it and
    /// materializes procedural neighbours that become exposed to air.
    pub fn set(&mut self, p: IVec3, value: MaterialId) -> bool {
        if !self.in_bounds(p) {
            return false;
        }
        let c = Self::chunk_of(p);
        let index = self.chunk_index(c).expect("in bounds");
        self.materialize(index);
        let m = CHUNK_SIZE - 1;
        let (x, y, z) = (p.x & m, p.y & m, p.z & m);
        let old = self.chunks[index].get(x, y, z).unwrap_or(AIR);
        if !self.chunks[index].set(x, y, z, value) {
            return false;
        }
        self.body.record_voxel(p, self.densities[old as usize], self.densities[value as usize]);
        self.mark_dirty(index, 1u64 << brick_index(x, y, z));
        self.wake_around(p);
        if value == AIR {
            self.expose_neighbors(p);
        }
        true
    }

    /// Converts a procedural chunk to explicit storage. No-op otherwise.
    pub fn materialize(&mut self, index: usize) {
        if matches!(self.chunks[index], Chunk::Procedural) {
            let coord = self.chunk_coord(index);
            self.chunks[index] = self.generator.generate_chunk(coord);
            self.mark_dirty(index, u64::MAX);
        }
    }

    /// Materializes procedural chunks across faces of `p` so freshly exposed rock shows its
    /// real layers instead of the GPU proxy.
    pub fn expose_neighbors(&mut self, p: IVec3) {
        let own = Self::chunk_of(p);
        for offset in FACE_NEIGHBORS {
            let c = Self::chunk_of(p + offset);
            if c != own {
                if let Some(i) = self.chunk_index(c) {
                    self.materialize(i);
                }
            }
        }
    }

    /// Marks bricks of a chunk for GPU upload.
    pub fn mark_dirty(&mut self, index: usize, bricks: u64) {
        if bricks == 0 {
            return;
        }
        if self.dirty_bricks[index] == 0 {
            self.dirty_list.push(index as u32);
        }
        self.dirty_bricks[index] |= bricks;
    }

    /// Takes all pending (chunk, dirty brick mask) pairs.
    pub fn drain_dirty(&mut self) -> Vec<(u32, u64)> {
        let list = std::mem::take(&mut self.dirty_list);
        list.into_iter()
            .map(|i| {
                let mask = std::mem::take(&mut self.dirty_bricks[i as usize]);
                (i, mask)
            })
            .collect()
    }

    /// Wakes a chunk for the simulation.
    pub fn request_wake(&mut self, index: usize) {
        if !self.wake_flags[index] {
            self.wake_flags[index] = true;
            self.wake_list.push(index as u32);
        }
    }

    /// Wakes the chunk containing `p` and every neighbour chunk that `p` touches.
    pub fn wake_around(&mut self, p: IVec3) {
        let m = CHUNK_SIZE - 1;
        let local = IVec3::new(p.x & m, p.y & m, p.z & m);
        let lo = IVec3::select(local.cmpeq(IVec3::ZERO), IVec3::NEG_ONE, IVec3::ZERO);
        let hi = IVec3::select(local.cmpeq(IVec3::splat(m)), IVec3::ONE, IVec3::ZERO);
        let c = Self::chunk_of(p);
        for dz in lo.z..=hi.z {
            for dy in lo.y..=hi.y {
                for dx in lo.x..=hi.x {
                    if let Some(i) = self.chunk_index(c + IVec3::new(dx, dy, dz)) {
                        self.request_wake(i);
                    }
                }
            }
        }
    }

    /// Wakes every chunk within `radius` voxels of `center` (e.g. after gravity changed there).
    pub fn wake_ball(&mut self, center: Vec3, radius: f32) {
        let reach = radius + CHUNK_SIZE as f32 * 0.87;
        let lo = Self::chunk_of((center - Vec3::splat(radius)).floor().as_ivec3());
        let hi = Self::chunk_of((center + Vec3::splat(radius)).floor().as_ivec3());
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let c = IVec3::new(x, y, z);
                    let chunk_center = (c * CHUNK_SIZE).as_vec3() + Vec3::splat(CHUNK_SIZE as f32 * 0.5);
                    if chunk_center.distance(center) <= reach {
                        if let Some(i) = self.chunk_index(c) {
                            self.request_wake(i);
                        }
                    }
                }
            }
        }
    }

    /// Takes all pending wake requests.
    pub fn drain_wake(&mut self) -> Vec<u32> {
        let list = std::mem::take(&mut self.wake_list);
        for &i in &list {
            self.wake_flags[i as usize] = false;
        }
        list
    }

    /// Moves a chunk out for exclusive processing, leaving a placeholder.
    ///
    /// Callers must not read the placeholder: the simulation only takes chunks of one
    /// checkerboard parity, whose neighbourhoods never overlap each other.
    pub fn take_chunk(&mut self, index: usize) -> Chunk {
        std::mem::replace(&mut self.chunks[index], Chunk::Uniform(AIR))
    }

    /// Returns a chunk taken with [`Self::take_chunk`].
    pub fn put_chunk(&mut self, index: usize, chunk: Chunk) {
        self.chunks[index] = chunk;
    }

    /// Approximate memory held by chunk storage, bytes.
    pub fn heap_bytes(&self) -> usize {
        self.chunks.iter().map(Chunk::heap_bytes).sum::<usize>()
            + self.chunks.len() * std::mem::size_of::<Chunk>()
    }
}

/// Mean density of the intact moon by radius, measured along evenly spread directions. The
/// result is the spherically symmetric reference the mass ledger deviates from.
fn measure_profile(generator: &Generator, materials: &MaterialRegistry, voxel_m: f32) -> MassProfile {
    const STEP: f32 = 1.0;
    let extent = (generator.height_range_global().1 + 8.0).ceil();
    let shells = (extent / STEP) as usize;
    let center = generator.center();
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    let dirs: Vec<Vec3> = (0..PROFILE_DIRECTIONS)
        .map(|i| {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / PROFILE_DIRECTIONS as f32;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let a = golden * i as f32;
            Vec3::new(a.cos() * r, y, a.sin() * r)
        })
        .collect();
    let density: Vec<f32> = (0..shells)
        .into_par_iter()
        .map(|i| {
            let r = (i as f32 + 0.5) * STEP;
            let sum: f32 = dirs
                .iter()
                .map(|&d| {
                    let p = (center + d * r).floor().as_ivec3();
                    materials.get(generator.voxel(p)).density
                })
                .sum();
            sum / dirs.len() as f32
        })
        .collect();
    MassProfile::from_shells(density, STEP, voxel_m)
}
