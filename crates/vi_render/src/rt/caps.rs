//! Whether the ray tracing renderer can run on this device, decided by features, limits and a
//! functional self-test; never by the GPU's name. The self-test also warms up the driver: the
//! first acceleration structure build is slow (seconds on Intel Arc, much more for a new executable).

use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

use super::occupancy::Prim;
use super::probe::Probe;
use super::RtScene;

/// Smallest limits the renderer relies on: a region BLAS holds up to 64 chunks.
const MIN_BLAS_PRIMITIVES: u32 = 64;

/// What the self-test measured.
#[derive(Clone, Debug)]
pub struct SelfTest {
    /// Wall time of the whole test including the first acceleration structure build, ms.
    pub ms: f32,
}

/// Static checks that need no GPU work. `regions` is the number of regions of the whole world.
pub fn check_device(device: &wgpu::Device, regions: u32) -> Result<(), String> {
    if !device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
        return Err("the device was created without ray query support".into());
    }
    let limits = device.limits();
    if limits.max_blas_primitive_count < MIN_BLAS_PRIMITIVES {
        return Err(format!("BLAS primitive limit {} is below {MIN_BLAS_PRIMITIVES}", limits.max_blas_primitive_count));
    }
    if limits.max_blas_geometry_count == 0 || limits.max_acceleration_structures_per_shader_stage == 0 {
        return Err("the device exposes no acceleration structure bindings".into());
    }
    if limits.max_tlas_instance_count < regions.min(4096) {
        return Err(format!("TLAS instance limit {} is too small", limits.max_tlas_instance_count));
    }
    Ok(())
}

fn solid(mask: &mut [u32; 16], x: usize, y: usize, z: usize) {
    let i = x + y * 8 + z * 64;
    mask[i >> 5] |= 1 << (i & 31);
}

/// Two chunks with known contents in a world of one region:
/// chunk 0 holds the single voxel (3, 4, 5); chunk 1 (x 8..16) holds the corners (8, 0, 0) and
/// (15, 7, 7) of its box, so a ray can cross its AABB through empty cells.
fn probe_prims() -> Vec<Prim> {
    let mut single = [0u32; 16];
    solid(&mut single, 3, 4, 5);
    let mut corners = [0u32; 16];
    solid(&mut corners, 0, 0, 0);
    solid(&mut corners, 7, 7, 7);
    vec![
        Prim { chunk: 0, min: [3, 4, 5], max: [4, 5, 6], lod: 1, mask: single },
        Prim { chunk: 1, min: [8, 0, 0], max: [16, 8, 8], lod: 1, mask: corners },
    ]
}

/// Builds the probe scene, traces rays with known answers and compares.
fn self_test(device: &wgpu::Device, queue: &wgpu::Queue, cache: Option<&wgpu::PipelineCache>) -> Result<SelfTest, String> {
    check_device(device, 1)?;
    let started = Instant::now();
    let mut scene = RtScene::new(device, 1, 1);
    scene.queue_changes(vec![(0, probe_prims())]);
    let built = scene.build(device, queue, 1);
    if built.regions != 1 || !built.tlas_built {
        return Err(format!("probe scene was not built: {built:?}"));
    }
    let down = [0.0, 0.0, 1.0];
    let rays = [
        // Hits the single voxel.
        ([3.5, 4.5, -4.0], down),
        // Misses the single voxel's box.
        ([6.5, 6.5, -4.0], down),
        // Crosses the second chunk's box through empty cells.
        ([11.5, 3.5, -4.0], down),
        // Hits a corner voxel of the second chunk.
        ([8.5, 0.5, -4.0], down),
        // From the far side, hits the other corner.
        ([15.5, 7.5, 20.0], [0.0, 0.0, -1.0]),
    ];
    let expected = [Some([3, 4, 5]), None, None, Some([8, 0, 0]), Some([15, 7, 7])];
    let got = Probe::new_cached(device, cache).trace(device, queue, &scene, &rays)?;
    if got != expected {
        return Err(format!("probe rays returned {got:?}, expected {expected:?}"));
    }
    Ok(SelfTest { ms: started.elapsed().as_secs_f32() * 1e3 })
}

/// Runs the ray-query self-test once per registry, on the calling thread.
pub(crate) fn run_self_test_once(registry: &crate::ShaderCache, device: &wgpu::Device, queue: &wgpu::Queue) {
    registry.rt_self_test.get_or_init(|| {
        let result = self_test(device, queue, registry.pipeline.as_ref());
        if result.is_ok() { registry.save(); }
        result
    });
}

/// Runs [`self_test`] on a worker thread so the first build does not stall the game.
pub fn spawn_self_test(
    device: wgpu::Device,
    queue: wgpu::Queue,
    registry: Option<std::sync::Arc<crate::ShaderCache>>,
) -> Receiver<Result<SelfTest, String>> {
    let (tx, rx) = mpsc::channel();
    let spawned = std::thread::Builder::new().name("rt-self-test".into()).spawn({
        let tx = tx.clone();
        move || {
            crate::wait_for_pipeline_jobs(std::time::Duration::from_secs(120));
            let result = match &registry {
                Some(registry) => registry.rt_self_test.get_or_init(|| {
                    let result = self_test(&device, &queue, registry.pipeline.as_ref());
                    if result.is_ok() { registry.save(); }
                    result
                }).clone(),
                None => self_test(&device, &queue, None),
            };
            let _ = tx.send(result);
        }
    });
    if let Err(e) = spawned {
        let _ = tx.send(Err(format!("could not start the self-test thread: {e}")));
    }
    rx
}
