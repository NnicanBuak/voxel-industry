//! GPU checks of the ray tracing mirror: rays through the TLAS must hit the same first voxel as a
//! CPU DDA over the resident voxels, also after edits, region growth and removal.

use std::collections::HashSet;

use glam::{DVec3, IVec3, Vec3};
use vi_core::{MaterialId, AIR};
use vi_world::chunk::{brick_index, voxel_index};
use vi_world::{Chunk, World};

use super::probe::Probe;
use super::RtScene;
use crate::voxel_buffers::GpuWorld;

const RAYS: usize = 4096;

/// Voxel as the exact-voxels DDA sees it: procedural regions are air, coarse samples fill their chunk.
fn resident(world: &World, hidden: &HashSet<IVec3>, p: IVec3) -> MaterialId {
    if hidden.contains(&p) || !world.in_bounds(p) {
        return AIR;
    }
    let c = World::chunk_of(p);
    let Some(index) = world.chunk_index(c) else { return AIR };
    let l = p - c * 32;
    match world.chunk(index) {
        Chunk::Procedural => AIR,
        Chunk::Uniform(m) => *m,
        Chunk::Coarse(samples) => samples[brick_index(l.x, l.y, l.z)],
        Chunk::Bricked(bricks) => bricks[brick_index(l.x, l.y, l.z)].get(voxel_index(l.x, l.y, l.z)),
    }
}

fn cpu_first_hit(world: &World, hidden: &HashSet<IVec3>, o: Vec3, d: Vec3) -> Option<IVec3> {
    let (o, d) = (o.as_dvec3(), d.as_dvec3());
    let mut cell = o.floor().as_ivec3();
    let step = IVec3::new(if d.x > 0.0 { 1 } else { -1 }, if d.y > 0.0 { 1 } else { -1 }, if d.z > 0.0 { 1 } else { -1 });
    let next = |k: usize| (cell[k] + (step[k] > 0) as i32) as f64;
    let mut t_max = DVec3::new((next(0) - o.x) / d.x, (next(1) - o.y) / d.y, (next(2) - o.z) / d.z);
    let t_delta = DVec3::new((1.0 / d.x).abs(), (1.0 / d.y).abs(), (1.0 / d.z).abs());
    for _ in 0..1200 {
        if resident(world, hidden, cell) != AIR {
            return Some(cell);
        }
        let k = if t_max.x <= t_max.y && t_max.x <= t_max.z { 0 } else if t_max.y <= t_max.z { 1 } else { 2 };
        cell[k] += step[k];
        t_max[k] += t_delta[k];
    }
    None
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn trace(gpu: &crate::Gpu, probe: &Probe, scene: &RtScene, rays: &[(Vec3, Vec3)]) -> Vec<Option<IVec3>> {
    let rays: Vec<_> = rays.iter().map(|(o, d)| (o.to_array(), d.to_array())).collect();
    let hits = probe.trace(&gpu.device, &gpu.queue, scene, &rays).unwrap();
    hits.into_iter().map(|h| h.map(IVec3::from_array)).collect()
}

struct Harness {
    gpu: crate::Gpu,
    world: World,
    gw: GpuWorld,
    scene: RtScene,
    hidden: HashSet<IVec3>,
    base: IVec3,
    probe: Probe,
}

impl Harness {
    fn new() -> Self {
        Self::new_sized(64)
    }

    fn new_sized(radius: u32) -> Self {
        Self::new_split(radius, 1)
    }

    fn new_split(radius: u32, split: u32) -> Self {
        let gpu = pollster::block_on(crate::Gpu::with_ray_tracing(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        assert!(gpu.ray_tracing, "this test needs ray query");
        let world = vi_world::test_util::small_world(radius);
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 6.0)).floor().as_ivec3();
        let mut gw = GpuWorld::new(&gpu.device, &gpu.queue, &world);
        gw.enable_rt_tracking(&world, true);
        let scene = RtScene::new(&gpu.device, world.dims() as u32, split);
        let probe = Probe::new(&gpu.device);
        Self { gpu, world, gw, scene, hidden: HashSet::new(), base, probe }
    }

    /// Sends world edits to the mirror: `sync` collects them, the scene applies up to `budget` regions.
    fn sync(&mut self, budget: usize) -> super::RtBuildStats {
        self.gw.sync(&self.gpu.device, &self.gpu.queue, &mut self.world);
        let changes = self.gw.take_rt_changes();
        self.scene.queue_changes(changes);
        self.scene.build(&self.gpu.device, &self.gpu.queue, budget)
    }

    fn fill(&mut self, min: IVec3, size: IVec3, m: MaterialId) {
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    assert!(self.world.set(self.base + min + IVec3::new(x, y, z), m) || m == AIR);
                }
            }
        }
    }

    fn rays(&self, seed: u64) -> Vec<(Vec3, Vec3)> {
        let mut rng = Lcg(seed);
        (0..RAYS)
            .map(|_| {
                let o = self.base.as_vec3() + Vec3::new(rng.next() * 100.0 - 30.0, 26.0 + rng.next() * 8.0, rng.next() * 100.0 - 30.0);
                let target = self.base.as_vec3() + Vec3::new(rng.next() * 100.0 - 30.0, rng.next() * 20.0 - 2.0, rng.next() * 100.0 - 30.0);
                (o, (target - o).normalize())
            })
            .collect()
    }

    fn gpu_hits(&self, rays: &[(Vec3, Vec3)]) -> Vec<Option<IVec3>> {
        trace(&self.gpu, &self.probe, &self.scene, rays)
    }

    /// Compares first hits; returns (rays that hit on the CPU, mismatches).
    fn compare(&self, label: &str, seed: u64) -> (usize, usize) {
        let rays = self.rays(seed);
        let gpu = self.gpu_hits(&rays);
        let (mut hits, mut wrong) = (0, 0);
        for ((o, d), g) in rays.iter().zip(&gpu) {
            let c = cpu_first_hit(&self.world, &self.hidden, *o, *d);
            hits += c.is_some() as usize;
            if c != *g {
                wrong += 1;
                if wrong <= 3 {
                    println!("{label}: ray {o:?} -> {d:?}: cpu {c:?}, gpu {g:?}");
                }
            }
        }
        println!("{label}: {hits} hits of {RAYS} rays, {wrong} mismatches; {:?}", self.scene.stats());
        assert!(wrong * 400 <= RAYS, "{label}: {wrong} of {RAYS} rays differ");
        (hits, wrong)
    }
}

#[test]
#[ignore = "requires a native GPU with Vulkan ray query"]
fn tlas_hits_match_cpu_dda_through_edits_growth_and_removal() {
    edit_sequence(1);
}

#[test]
#[ignore = "requires a native GPU with Vulkan ray query"]
fn split_blas_blocks_match_cpu_dda_through_edits() {
    edit_sequence(2);
    edit_sequence(4);
}

fn edit_sequence(split: u32) {
    println!("--- BLAS split {split}");
    let mut h = Harness::new_split(64, split);
    let rock = h.world.materials().require("anorthosite").unwrap();

    // Stairs plus a floating slab: several regions, mixed uniform and dense chunks.
    for y in 0..12 {
        for x in 0..6 {
            for z in 0..6 {
                if x + z > y / 2 {
                    h.world.set(h.base + IVec3::new(x, y, z), rock);
                }
            }
        }
    }
    h.fill(IVec3::new(8, 4, -8), IVec3::new(20, 3, 20), rock);
    let built = h.sync(usize::MAX);
    assert!(built.regions > 0 && built.tlas_built && built.queued_left == 0, "{built:?}");
    let (hits, _) = h.compare("initial", 1);
    assert!(hits > 200, "scene should be visible, got {hits}");
    let initial = h.scene.stats();

    // Dig into existing regions (same BLAS class, new contents).
    h.fill(IVec3::new(1, 0, 1), IVec3::new(3, 12, 3), AIR);
    let built = h.sync(usize::MAX);
    assert!(built.tlas_built);
    h.compare("dug", 2);

    // Grains in flight leave holes in the GPU copy.
    let cells = [IVec3::new(5, 11, 5), IVec3::new(4, 11, 5), IVec3::new(5, 11, 4), IVec3::new(10, 6, 0)];
    h.gw.set_hidden(cells.iter().map(|c| h.base + *c));
    h.hidden = cells.iter().map(|c| h.base + *c).collect();
    h.sync(usize::MAX);
    h.compare("hidden", 3);

    // A big block in a new area grows regions from a few chunks to many.
    h.fill(IVec3::new(-20, 0, -20), IVec3::new(20, 20, 20), rock);
    let built = h.sync(usize::MAX);
    assert!(built.blas_created > 0);
    let grown = h.scene.stats();
    assert!(grown.prims > initial.prims && grown.regions >= initial.regions);
    h.compare("grown", 4);

    // Removing the block removes whole regions again.
    h.fill(IVec3::new(-20, 0, -20), IVec3::new(20, 20, 20), AIR);
    let built = h.sync(usize::MAX);
    assert!(built.removed > 0, "{built:?}");
    h.compare("removed", 5);

    // A budget spreads the work over several builds and still converges.
    h.fill(IVec3::new(-20, 0, -20), IVec3::new(20, 20, 20), rock);
    h.gw.sync(&h.gpu.device, &h.gpu.queue, &mut h.world);
    let changes = h.gw.take_rt_changes();
    h.scene.queue_changes(changes);
    let first = h.scene.build(&h.gpu.device, &h.gpu.queue, 2);
    // The budget counts regions; a split region yields several BLAS.
    assert!(first.regions + first.removed <= 2 * (split as u32).pow(3) && first.queued_left > 0, "{first:?}");
    let mut rounds = 1;
    while h.scene.stats().queued > 0 {
        h.scene.build(&h.gpu.device, &h.gpu.queue, 2);
        rounds += 1;
        assert!(rounds < 100);
    }
    println!("budgeted build took {rounds} rounds");
    h.compare("budgeted", 6);
}

fn rock_region() -> Vec<super::Prim> {
    super::region_prims(&Chunk::Uniform(1), &[])
}

#[test]
#[ignore = "requires a native GPU with Vulkan ray query"]
fn pool_and_tlas_grow_with_many_regions() {
    let gpu = pollster::block_on(crate::Gpu::with_ray_tracing(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
    assert!(gpu.ray_tracing, "this test needs ray query");
    let probe = Probe::new(&gpu.device);
    // 8³ solid regions: 512 instances and 32 768 chunks, past the initial 256 and 4096.
    let dims = 8usize;
    let mut scene = RtScene::new(&gpu.device, dims as u32, 1);
    let before = scene.generation;
    scene.queue_changes((0..dims * dims * dims).map(|i| (i, rock_region())).collect());
    let built = scene.build(&gpu.device, &gpu.queue, usize::MAX);
    assert_eq!((built.regions, built.queued_left), (512, 0), "{built:?}");
    assert!(scene.generation > before, "buffers or TLAS were reallocated");
    assert_eq!(scene.stats().prims, 32768);

    let straight_down: Vec<(Vec3, Vec3)> = (0..RAYS)
        .map(|i| (Vec3::new((i * 7 % 256) as f32 + 0.5, 300.0, (i * 13 % 256) as f32 + 0.5), -Vec3::Y))
        .collect();
    let check = |scene: &RtScene, expect: &dyn Fn(Vec3) -> Option<IVec3>, label: &str| {
        let hits = trace(&gpu, &probe, scene, &straight_down);
        let wrong = straight_down.iter().zip(&hits).filter(|((o, _), g)| expect(*o) != **g).count();
        println!("{label}: {wrong} of {RAYS} rays differ; {:?}", scene.stats());
        assert_eq!(wrong, 0, "{label}");
    };
    check(&scene, &|o| Some(IVec3::new(o.x as i32, 255, o.z as i32)), "full cube");

    // Drop every region of the top layer: the first solid voxel is one layer lower.
    // Region index is x + y·n + z·n².
    let top: Vec<_> = (0..dims * dims).map(|i| (i % dims + (dims - 1) * dims + i / dims * dims * dims, Vec::new())).collect();
    scene.queue_changes(top);
    let built = scene.build(&gpu.device, &gpu.queue, usize::MAX);
    assert_eq!(built.removed, 64, "{built:?}");
    check(&scene, &|o| Some(IVec3::new(o.x as i32, 223, o.z as i32)), "top layer removed");
}

/// Cost of the mirror on terrain the size of the benchmark world. Prints numbers; run with `--nocapture`.
#[test]
#[ignore = "requires a native GPU with Vulkan ray query; prints build cost and memory"]
fn terrain_build_cost() {
    let mut h = Harness::new_sized(700);
    let center = h.world.center() + Vec3::Y * h.world.generator().surface_radius(Vec3::Y);
    h.world.prepare_region(center - Vec3::new(450.0, 60.0, 450.0), center + Vec3::new(450.0, 30.0, 450.0));
    let resident = h.world.resident_chunks().count();
    let t = std::time::Instant::now();
    h.gw.sync(&h.gpu.device, &h.gpu.queue, &mut h.world);
    let sync_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    let changes = h.gw.take_rt_changes();
    h.scene.queue_changes(changes);
    let occupancy_ms = t.elapsed().as_secs_f64() * 1e3;
    let allocated = |h: &Harness| h.gpu.device.generate_allocator_report().map(|r| r.total_allocated_bytes);
    let before_build = allocated(&h);
    let t = std::time::Instant::now();
    let first = h.scene.build(&h.gpu.device, &h.gpu.queue, usize::MAX);
    h.gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let first_ms = t.elapsed().as_secs_f64() * 1e3;
    if let (Some(a), Some(b)) = (before_build, allocated(&h)) {
        // Scratch freed after the build can leave the total below the starting point: use a signed delta.
        println!("device memory changed by {:.2} MiB with the first build (BLAS, TLAS, scratch)", (b as f64 - a as f64) / 1048576.0);
    }
    let stats = h.scene.stats();
    println!("resident regions {resident}; GpuWorld sync (with occupancy) {sync_ms:.0} ms");
    println!("first build: {first:?}; wall incl. GPU {first_ms:.1} ms");
    println!("{stats:?}; data {:.2} MiB; voxel buffers {:.1} MiB", stats.data_bytes as f64 / 1048576.0,
        h.gw.stats.gpu_bytes as f64 / 1048576.0);
    println!("queue_changes {occupancy_ms:.1} ms");

    // Steady state: the same 642 regions rebuilt once more (driver kernels are warm now).
    let all: Vec<_> = h.world.resident_chunks().map(|(i, c)| (i, super::region_prims(c, &[]))).collect();
    h.scene.queue_changes(all);
    let t = std::time::Instant::now();
    let again = h.scene.build(&h.gpu.device, &h.gpu.queue, usize::MAX);
    h.gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    println!("rebuild of everything: {again:?}; wall incl. GPU {:.1} ms", t.elapsed().as_secs_f64() * 1e3);

    // Dig the top solid voxel of a few columns, then rebuild the touched regions.
    let mut times = Vec::new();
    for round in 0..10 {
        for k in 0..4 {
            let (x, z) = (center.x as i32 + round * 37 + k * 90 - 150, center.z as i32 + round * 29 - k * 70);
            let mut y = center.y as i32 + 40;
            while h.world.get(IVec3::new(x, y, z)) == AIR && y > center.y as i32 - 40 { y -= 1; }
            h.world.set(IVec3::new(x, y, z), AIR);
        }
        let t = std::time::Instant::now();
        let built = h.sync(usize::MAX);
        h.gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        times.push((format!("{:.2}", t.elapsed().as_secs_f64() * 1e3), built.regions, built.blas_created));
    }
    println!("edit rebuilds (ms wall incl. GPU, regions, blas created): {times:?}");
}
