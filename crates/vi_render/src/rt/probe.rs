//! Standalone ray probe over an [`RtScene`]: first solid voxel per ray, read back to the CPU. Used by
//! the startup self-test and by the GPU tests; the frame passes live in [`super::frame`].

use crate::PipelineGate as _;
use super::RtScene;

pub struct Probe {
    pipeline: wgpu::ComputePipeline,
}

impl Probe {
    #[cfg(test)]
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_cached(device, None)
    }

    pub(crate) fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rt probe"),
            source: wgpu::ShaderSource::Wgsl(include_str!("probe.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline_gated(&wgpu::ComputePipelineDescriptor {
            label: Some("rt probe"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache,
        });
        Self { pipeline }
    }

    /// First solid voxel of each (origin, direction) ray, or `None`. Blocks until the GPU is done.
    pub fn trace(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &RtScene,
        rays: &[([f32; 3], [f32; 3])],
    ) -> Result<Vec<Option<[i32; 3]>>, String> {
        use wgpu::util::DeviceExt;
        let data: Vec<[f32; 4]> = rays.iter().flat_map(|(o, d)| [[o[0], o[1], o[2], 0.0], [d[0], d[1], d[2], 0.0]]).collect();
        let ray_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt probe rays"),
            contents: bytemuck::cast_slice(&data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let size = rays.len() as u64 * 16;
        let hit_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt probe hits"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt probe readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt probe"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: scene.tlas().as_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: scene.aabb_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: scene.mask_buffer().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ray_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: hit_buf.as_entire_binding() },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(rays.len().div_ceil(64) as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&hit_buf, 0, &read, 0, size);
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("device poll: {e}"))?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("readback: {e}"))?;
        let out: Vec<[i32; 4]> = bytemuck::cast_slice(&read.slice(..).get_mapped_range().map_err(|e| e.to_string())?).to_vec();
        Ok(out.iter().map(|h| (h[3] != 0).then_some([h[0], h[1], h[2]])).collect())
    }
}
