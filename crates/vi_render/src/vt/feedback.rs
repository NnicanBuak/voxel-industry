//! GPU feedback: a reduced-resolution depth pass over visible SVT draws sets one bit per wanted
//! page table entry. The bitset deduplicates on the GPU for free (one bit per page), and a ring
//! of mappable copies brings it back a few frames later without stalling.
use crate::PipelineGate as _;
use std::sync::{
    atomic::{AtomicU8, Ordering::{Acquire, Release}},
    Arc,
};

const FREE: u8 = 0;
/// The copy is in a command buffer that has been (or is about to be) submitted.
const RECORDED: u8 = 1;
const MAPPING: u8 = 2;
const READY: u8 = 3;
const FAILED: u8 = 4;
/// Frames of feedback in flight; a busy ring skips feedback instead of waiting.
const RING: usize = 3;

struct RingSlot {
    buffer: wgpu::Buffer,
    words: u32,
    generation: u32,
    state: Arc<AtomicU8>,
}

pub(crate) struct Feedback {
    requests: wgpu::Buffer,
    words: u32,
    pub group: wgpu::BindGroup,
    ring: Vec<RingSlot>,
    /// Ring slot receiving the current frame's copy, chosen by `begin`.
    recording: Option<usize>,
    depth: Option<((u32, u32), wgpu::TextureView)>,
    /// Bumped when the table layout changes; older readbacks are discarded.
    generation: u32,
}

/// Group 3 layout of the feedback pass: page table, parameters and the request bitset.
pub(crate) fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("SVT feedback"),
        entries: &[
            storage(0, true),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            storage(10, false),
        ],
    })
}

/// Depth-only pipeline running `fs_vt_feedback` over the regular glTF vertex stream.
pub(crate) fn pipeline(device: &wgpu::Device, shader: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, attributes: &[wgpu::VertexAttribute], cache: Option<&wgpu::PipelineCache>) -> wgpu::RenderPipeline {
    device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
        label: Some("SVT feedback"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_model"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<crate::model::Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes,
            })],
        },
        fragment: Some(wgpu::FragmentState { module: shader, entry_point: Some("fs_vt_feedback"), compilation_options: Default::default(), targets: &[] }),
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache,
    })
}

impl Feedback {
    pub fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, table: &wgpu::Buffer, params: &wgpu::Buffer, table_words: u32, generation: u32) -> Self {
        let words = table_words.div_ceil(32).max(1);
        let requests = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("SVT feedback requests"),
            size: words as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("SVT feedback"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: table.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: requests.as_entire_binding() },
            ],
        });
        let ring = (0..RING)
            .map(|_| RingSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("SVT feedback readback"),
                    size: words as u64 * 4,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                words,
                generation,
                state: Default::default(),
            })
            .collect();
        Self { requests, words, group, ring, recording: None, depth: None, generation }
    }

    pub fn bytes(&self) -> u64 {
        self.words as u64 * 4 * (1 + RING as u64)
    }

    /// Reads finished copies and starts mapping recorded ones. Returns set bits of the newest
    /// result that still matches the current table layout.
    pub fn poll(&mut self) -> Option<Vec<u32>> {
        let mut out = None;
        for slot in &mut self.ring {
            match slot.state.load(Acquire) {
                READY => {
                    if slot.generation == self.generation {
                        let data = slot.buffer.slice(..).get_mapped_range().unwrap();
                        out = Some(set_bits(bytemuck::cast_slice(&data)));
                    }
                    slot.buffer.unmap();
                    slot.state.store(FREE, Release);
                }
                FAILED => slot.state.store(FREE, Release),
                RECORDED => {
                    slot.state.store(MAPPING, Release);
                    let state = slot.state.clone();
                    slot.buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
                        state.store(if result.is_ok() { READY } else { FAILED }, Release);
                    });
                }
                _ => {}
            }
        }
        out
    }

    /// Reserves a ring slot and the depth target; `None` when every slot is still busy.
    pub fn begin(&mut self, device: &wgpu::Device, size: (u32, u32)) -> Option<&wgpu::TextureView> {
        let index = self.ring.iter().position(|s| s.state.load(Acquire) == FREE && s.words == self.words)?;
        self.recording = Some(index);
        self.ring[index].generation = self.generation;
        if self.depth.as_ref().is_none_or(|(s, _)| *s != size) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("SVT feedback depth"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            self.depth = Some((size, texture.create_view(&Default::default())));
        }
        self.depth.as_ref().map(|(_, view)| view)
    }

    pub fn depth_view(&self) -> Option<&wgpu::TextureView> {
        self.recording.and(self.depth.as_ref().map(|(_, view)| view))
    }

    pub fn clear(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.requests, 0, None);
    }

    /// Copies this frame's requests into the reserved ring slot.
    pub fn finish(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(index) = self.recording.take() {
            let slot = &self.ring[index];
            encoder.copy_buffer_to_buffer(&self.requests, 0, &slot.buffer, 0, self.words as u64 * 4);
            slot.state.store(RECORDED, Release);
        }
    }
}

/// Entry indices of the set bits.
pub(crate) fn set_bits(words: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for (i, &word) in words.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros();
            out.push(i as u32 * 32 + bit);
            bits &= bits - 1;
        }
    }
    out
}
