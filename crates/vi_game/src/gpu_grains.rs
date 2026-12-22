//! Experimental single-player compute path for individual airborne grains.
//! The renderer device is shared, not recreated. World updates remain CPU-owned;
//! GPU queries only read packed exact occupancy and return independent trajectories.
use anyhow::{Context, Result, anyhow, ensure};
use glam::Vec3;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use vi_world::debris::{
    GrainFlightAccelerator, GrainFlightAnswer, GrainFlightFate, GrainFlightQuery,
};
use wgpu::util::DeviceExt;

static DEVICE: OnceLock<Mutex<Option<(wgpu::Device, wgpu::Queue)>>> = OnceLock::new();

pub(crate) fn register_device(device: &wgpu::Device, queue: &wgpu::Queue) {
    *DEVICE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some((device.clone(), queue.clone()));
}

pub(crate) struct GpuGrains {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    failed: bool,
    report_start: Instant,
    report_batches: u32,
    report_grains: usize,
    report_ms: f64,
    total_batches: u64,
}

impl GpuGrains {
    pub(crate) fn registered_device_available() -> bool {
        DEVICE
            .get()
            .is_some_and(|d| d.lock().unwrap_or_else(|e| e.into_inner()).is_some())
    }
    pub(crate) fn from_registered_device() -> Result<Option<Self>> {
        let handles = DEVICE
            .get()
            .and_then(|d| d.lock().unwrap_or_else(|e| e.into_inner()).clone());
        let Some((device, queue)) = handles else {
            return Ok(None);
        };
        Self::new(device, queue).map(Some)
    }

    fn new(device: wgpu::Device, queue: wgpu::Queue) -> Result<Self> {
        let limits = device.limits();
        ensure!(
            limits.max_compute_invocations_per_workgroup >= 64
                && limits.max_compute_workgroup_size_x >= 64
                && limits.max_storage_buffers_per_shader_stage >= 3,
            "GPU compute limits too low for grains"
        );
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("airborne grain compute"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_grains.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("airborne grain compute"),
            layout: None,
            module: &shader,
            entry_point: Some("integrate"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(anyhow!("grain compute pipeline: {error}"));
        }
        log::info!("Experimental GPU grain backend available; other simulation remains on CPU");
        Ok(Self {
            device,
            queue,
            pipeline,
            failed: false,
            report_start: Instant::now(),
            report_batches: 0,
            report_grains: 0,
            report_ms: 0.0,
            total_batches: 0,
        })
    }

    fn run(
        &mut self,
        queries: &[GrainFlightQuery],
        occupancy: &[u32],
        budget: Duration,
    ) -> Result<Vec<Option<GrainFlightAnswer>>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let start = Instant::now();
        let mut input = Vec::with_capacity(queries.len() * 64);
        for q in queries {
            for v in q
                .position
                .into_iter()
                .chain(q.velocity)
                .chain(q.velocity_delta)
            {
                input.extend(v.to_le_bytes());
            }
            for v in q.tile {
                input.extend(v.to_le_bytes());
            }
        }
        let occupancy: Vec<u8> = occupancy
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let output_size = (queries.len() * 32) as u64;
        let limits = self.device.limits();
        let max = limits.max_storage_buffer_binding_size as u64;
        ensure!(
            input.len() as u64 <= max
                && occupancy.len() as u64 <= max
                && output_size <= max
                && output_size <= limits.max_buffer_size
                && input.len() as u64 <= limits.max_buffer_size
                && occupancy.len() as u64 <= limits.max_buffer_size,
            "grain compute storage limits exceeded"
        );
        ensure!(
            queries.len().div_ceil(64) <= limits.max_compute_workgroups_per_dimension as usize,
            "grain dispatch limit exceeded"
        );
        let make_input = |label, contents: &[u8]| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        let input = make_input("grain queries", &input);
        let occupancy = make_input("grain exact occupancy", &occupancy);
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grain trajectories"),
            size: output_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grain trajectories readback"),
            size: output_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grain compute I/O"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: occupancy.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(queries.len().div_ceil(64) as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_size);
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        // On a saturated or lost render device, never keep the simulation worker
        // waiting indefinitely. No authoritative CPU state has changed yet.
        let deadline = start + budget;
        loop {
            self.device
                .poll(wgpu::PollType::Poll)
                .context("grain GPU poll")?;
            match rx.try_recv() {
                Ok(result) => {
                    result.context("grain result map")?;
                    break;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    return Err(anyhow!("grain GPU map cancelled"));
                }
                Err(std::sync::mpsc::TryRecvError::Empty) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_micros(100))
                }
                Err(_) => return Err(anyhow!("grain GPU readback missed the bounded deadline")),
            }
        }
        let mapped = readback
            .slice(..)
            .get_mapped_range()
            .context("grain result readback")?;
        let results = mapped
            .chunks_exact(32)
            .map(|b| {
                let f = |i: usize| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
                let fate = match f(3) {
                    0.0 => GrainFlightFate::Flying,
                    1.0 => GrainFlightFate::Land,
                    2.0 => GrainFlightFate::Escape,
                    _ => return None,
                };
                let position = Vec3::new(f(0), f(1), f(2));
                let velocity = Vec3::new(f(4), f(5), f(6));
                (position.is_finite() && velocity.is_finite()).then_some(GrainFlightAnswer {
                    position,
                    velocity,
                    fate,
                })
            })
            .collect();
        drop(mapped);
        readback.unmap();
        log::trace!(
            "GPU grains: {} queries, {:.2}ms upload/dispatch/readback",
            queries.len(),
            start.elapsed().as_secs_f64() * 1000.0
        );
        Ok(results)
    }
}

impl GrainFlightAccelerator for GpuGrains {
    fn available(&self) -> bool {
        !self.failed
    }
    fn observe_preparation(&mut self, elapsed: Duration, grains: usize, tiles: usize) {
        if elapsed >= Duration::from_millis(2) {
            self.failed = true;
            log::warn!(
                "GPU grain preparation exceeded 2 ms ({grains} grains, {tiles} tiles, {:.3} ms); CPU for this world",
                elapsed.as_secs_f64() * 1000.0
            );
        } else if grains >= 1024 {
            log::trace!(
                "GPU grain occupancy: {grains} grains, {tiles} tiles, {:.3} ms",
                elapsed.as_secs_f64() * 1000.0
            );
        }
    }
    fn integrate(
        &mut self,
        queries: &[GrainFlightQuery],
        occupancy: &[u32],
    ) -> Option<Vec<Option<GrainFlightAnswer>>> {
        if self.failed {
            return None;
        }
        let start = Instant::now();
        let budget = Duration::from_millis(8);
        match self.run(queries, occupancy, budget) {
            Ok(result) => {
                let elapsed = start.elapsed();
                self.total_batches += 1;
                self.report_batches += 1;
                self.report_grains += result.iter().flatten().count();
                self.report_ms += elapsed.as_secs_f64() * 1000.0;
                if self.total_batches == 1 || self.report_start.elapsed() >= Duration::from_secs(2)
                {
                    log::info!(
                        "gpu_grains batches={} actual_grains={} mean_upload_dispatch_readback_ms={:.3} (CPU occupancy prep and settlement excluded)",
                        self.report_batches,
                        self.report_grains,
                        self.report_ms / f64::from(self.report_batches)
                    );
                    self.report_start = Instant::now();
                    self.report_batches = 0;
                    self.report_grains = 0;
                    self.report_ms = 0.0;
                }
                if elapsed > budget {
                    self.failed = true;
                    log::warn!(
                        "GPU grain integration exceeded 8 ms; future ticks use CPU in this world"
                    );
                }
                Some(result)
            }
            Err(error) => {
                self.failed = true;
                log::warn!(
                    "GPU grain integration disabled for this world; CPU fallback: {error:#}"
                );
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a real compatible GPU; checks actual compute, not a CPU mock"]
    fn gpu_grain_sweep_hits_voxel_and_escapes_world() {
        let gpu = pollster::block_on(vi_render::Gpu::new(
            vi_render::Gpu::default_instance(),
            None,
        ))
        .unwrap();
        let mut backend = GpuGrains::new(gpu.device, gpu.queue).unwrap();
        let query = |pos: Vec3, vel: Vec3| GrainFlightQuery {
            position: pos.extend(1.0).to_array(),
            velocity: vel.extend(0.0).to_array(),
            velocity_delta: [0.0, 0.0, 0.0, 24.0],
            tile: [0, 0, 0, 0],
        };
        let mut occupancy = vec![0u32; 432];
        // Local cell (2,1,1), in storage brick zero, bit 74.
        occupancy[2] |= 1 << 10;
        let queries = [
            query(Vec3::new(1.0, 1.5, 1.5), Vec3::X * 2.0),
            query(Vec3::new(23.5, 4.5, 4.5), Vec3::X),
            query(Vec3::new(10.5, 10.5, 10.5), Vec3::Y),
        ];
        let result = backend
            .run(&queries, &occupancy, Duration::from_secs(2))
            .unwrap();
        assert_eq!(result[0].unwrap().fate, GrainFlightFate::Land);
        assert_eq!(result[0].unwrap().position, Vec3::new(1.5, 1.5, 1.5));
        assert_eq!(result[1].unwrap().fate, GrainFlightFate::Escape);
        assert_eq!(result[2].unwrap().position, Vec3::new(10.5, 11.5, 10.5));
    }
}
