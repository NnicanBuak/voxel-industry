//! Nonblocking GPU feedback for the Samples ray budget. Reconstruction, cache updates and
//! compositing are charged before choosing how many primary samples to trace next frame.
use std::sync::mpsc::{self, Receiver};

pub(crate) const SAMPLE_TILE: u32 = 8;
pub(crate) const SAMPLE_FRAME_MS: f32 = 8.0;

#[derive(Clone, Copy, Debug, Default)]
pub struct SamplesStats {
    pub rays: u32,
    pub pixels: u32,
    pub completed_sweeps: u32,
    pub trace_ms: f32,
    /// All renderer passes, excluding CPU simulation, UI and presentation.
    pub render_ms: f32,
}

struct Readback {
    buffer: wgpu::Buffer,
    recorded: bool,
    mapping: Option<Receiver<Result<(), wgpu::BufferAsyncError>>>,
    rays: u32,
    seeded: bool,
}

pub(crate) struct SampleBudget {
    readbacks: Vec<Readback>,
    rays_per_ms: Option<f32>,
    overhead_ms: f32,
    previous_count: u32,
    pub stats: SamplesStats,
}

impl SampleBudget {
    pub fn new(device: &wgpu::Device, timestamps: u32) -> Self {
        let readbacks = if device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            (0..3)
                .map(|_| Readback {
                    buffer: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("sample budget readback"),
                        size: timestamps as u64 * 8,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }),
                    recorded: false,
                    mapping: None,
                    rays: 0,
                    seeded: false,
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            readbacks,
            rays_per_ms: None,
            overhead_ms: 0.0,
            previous_count: 0,
            stats: SamplesStats::default(),
        }
    }

    pub fn poll(&mut self, device: &wgpu::Device, period: f32) {
        for slot in &mut self.readbacks {
            if slot.recorded {
                let (tx, rx) = mpsc::channel();
                slot.buffer
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let _ = tx.send(result);
                    });
                slot.mapping = Some(rx);
                slot.recorded = false;
            }
        }
        let _ = device.poll(wgpu::PollType::Poll);
        let mut observations = Vec::new();
        for slot in &mut self.readbacks {
            let result = slot.mapping.as_ref().and_then(|rx| rx.try_recv().ok());
            if let Some(result) = result {
                if result.is_ok() {
                    let data = slot.buffer.slice(..).get_mapped_range().unwrap();
                    let ticks: &[u64] = bytemuck::cast_slice(&data);
                    let ms = |i: usize| {
                        ticks[i * 2 + 1].saturating_sub(ticks[i * 2]) as f32 * period / 1e6
                    };
                    let trace = ms(0) + ms(1);
                    let overhead = ms(2) + ms(3) + ms(6) + ms(7) + ms(8)
                        + if slot.seeded { ms(9) + ms(10) } else { 0.0 };
                    observations.push((slot.rays, trace, overhead));
                    drop(data);
                    slot.buffer.unmap();
                }
                slot.mapping = None;
            }
        }
        for (rays, trace, overhead) in observations {
            self.observe(rays, trace, overhead);
        }
    }

    fn observe(&mut self, rays: u32, trace_ms: f32, overhead_ms: f32) {
        if rays == 0 || !trace_ms.is_finite() || trace_ms <= 0.0 || !overhead_ms.is_finite() {
            return;
        }
        let rate = rays as f32 / trace_ms;
        self.rays_per_ms = Some(
            self.rays_per_ms
                .map_or(rate, |old| old * 0.35 + rate * 0.65),
        );
        self.overhead_ms = overhead_ms;
        self.stats.trace_ms = trace_ms;
        self.stats.render_ms = trace_ms + overhead_ms;
    }

    pub fn count(&mut self, tiles: u32, sweep: u32) -> u32 {
        // At least one new sample per tile keeps every part of a moving view visible.
        // Start at 1/16 of a full image before the first GPU measurement arrives.
        let requested = self.rays_per_ms.map_or(tiles.saturating_mul(4), |rate| {
            ((SAMPLE_FRAME_MS - self.overhead_ms).max(0.25) * rate) as u32
        });
        let growth_limit = self
            .previous_count
            .max(tiles.saturating_mul(4))
            .saturating_mul(5)
            / 4;
        let count = (requested.min(growth_limit).clamp(tiles, sweep) / tiles).max(1) * tiles;
        self.previous_count = count;
        count
    }

    pub fn record(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        resolved: &wgpu::Buffer,
        rays: u32,
        seeded: bool,
    ) {
        if let Some(slot) = self
            .readbacks
            .iter_mut()
            .find(|slot| !slot.recorded && slot.mapping.is_none())
        {
            encoder.copy_buffer_to_buffer(resolved, 0, &slot.buffer, 0, slot.buffer.size());
            slot.rays = rays;
            slot.seeded = seeded;
            slot.recorded = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget() -> SampleBudget {
        SampleBudget {
            readbacks: Vec::new(),
            rays_per_ms: None,
            overhead_ms: 0.0,
            previous_count: 0,
            stats: SamplesStats::default(),
        }
    }

    #[test]
    fn sample_work_falls_when_tracing_or_reconstruction_exceeds_budget() {
        let mut budget = budget();
        let initial = budget.count(1024, 65536);
        budget.observe(initial, 16.0, 1.0);
        let expensive = budget.count(1024, 65536);
        assert!(expensive < initial);
        budget.observe(expensive, 1.0, 7.9);
        assert_eq!(budget.count(1024, 65536), 1024);
    }

    #[test]
    fn sample_work_grows_gradually_without_exceeding_a_sweep() {
        let mut budget = budget();
        let mut last = budget.count(1024, 65536);
        for _ in 0..64 {
            budget.observe(last, 0.5, 0.1);
            let next = budget.count(1024, 65536);
            assert!(next <= last * 5 / 4);
            assert!(next <= 65536);
            last = next;
        }
        assert_eq!(last, 65536);
    }
}
