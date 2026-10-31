use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Mat4, Quat, Vec2, Vec3, Vec4};
use vi_core::{MaterialRegistry, MaterialState};
use vi_world::{World, CHUNK_SIZE};

use crate::clipmaps::{ClipLevel, Clipmaps, CLIP_LEVELS};
use crate::smooth_volume::SmoothVolume;
use crate::sample_budget::{SampleBudget, SamplesStats, SAMPLE_TILE};
use crate::sample_lighting::{self, LightLayouts, SampleLighting};
use crate::near_raster::{NearRaster, RasterStats};
use crate::voxel_buffers::{GpuWorld, UploadStats};

/// Apparent angular radius of the sun disk, radians. Mirrors `SUN_RADIUS` in common.wgsl.
pub const SUN_ANGULAR_RADIUS: f32 = 0.010;
/// Near plane for rasterized objects and depth, voxels.
const NEAR: f32 = 0.05;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Progressive history: reversed-Z depth (0 = sky) and the view stamp it was traced for.
const HISTORY_AUX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;
/// Near raster pass: index + 1 of the face under each pixel, 0 = none.
const RASTER_ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
/// View stamps stay exactly representable in the f32 history channel.
const STAMP_WRAP: u32 = 1 << 20;
const FEEDBACK_WORDS: usize = 65_536;
/// Flights drawn at once; the rest of a very large event is not animated.
const MAX_PARTICLES: usize = 131_072;

fn depth_state(compare: wgpu::CompareFunction) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: true,
        depth_compare: compare,
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

fn wireframe_depth_state() -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        depth_write_enabled: false,
        ..depth_state(wgpu::CompareFunction::GreaterEqual)
    }
}

fn strip_shader_region(source: &str, start: &str, end: &str) -> String {
    let (before, remainder) = source
        .split_once(start)
        .expect("shader region start marker must exist");
    let (_, after) = remainder
        .split_once(end)
        .expect("shader region end marker must exist");
    format!("{before}{after}")
}

fn create_world_shader_module(
    device: &wgpu::Device,
    label: &'static str,
    common: &str,
    pass: &str,
) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                "const BUILDING_GRID_INV: f32 = {:?};\n{common}\n{pass}",
                vi_core::units::BUILDING_BLOCK_VOXELS.recip(),
            )
            .into(),
        ),
    })
}

fn make_object_pipeline(device: &wgpu::Device, shader: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout,
    vertex: &'static str, fragment: &'static str, cull_mode: Option<wgpu::Face>, cache: Option<&wgpu::PipelineCache>) -> wgpu::RenderPipeline {
    let attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x3, 3 => Uint32, 4 => Float32x4];
    let geometry = fragment == "fs_object_geometry";
    let wireframe = fragment == "fs_object_wire";
    let marker = fragment.starts_with("fs_marker_");
    let constants = [("EVALUATE_SHADOWS", if geometry { 0.0 } else { 1.0 })];
    let mut targets = if geometry { sample_lighting::geometry_targets().to_vec() } else if fragment == "fs_object_samples" { VoxelRenderer::history_targets(None).to_vec() } else { VoxelRenderer::hdr_targets().to_vec() };
    if wireframe {
        targets[0].as_mut().unwrap().blend = Some(wgpu::BlendState::ALPHA_BLENDING);
    }
    let mut depth = depth_state(if fragment == "fs_marker_occluded" { wgpu::CompareFunction::Less } else { wgpu::CompareFunction::GreaterEqual });
    depth.depth_write_enabled = !wireframe && !marker;
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fragment), layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader, entry_point: Some(vertex),
            buffers: &[wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<ObjectInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance, attributes: &attributes }],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState { module: shader, entry_point: Some(fragment),
            targets: &targets, compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() } }),
        primitive: wgpu::PrimitiveState { cull_mode, ..Default::default() },
        depth_stencil: Some(depth),
        multisample: Default::default(), multiview: None, cache,
    })
}

fn make_particle_pipeline(device: &wgpu::Device, shader: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout,
    fragment: &'static str, cache: Option<&wgpu::PipelineCache>) -> wgpu::RenderPipeline {
    let samples = fragment == "fs_particle_samples";
    let geometry = fragment == "fs_particle_geometry";
    let wireframe = fragment == "fs_particle_wire";
    let constants = [("EVALUATE_SHADOWS", if geometry { 0.0 } else { 1.0 })];
    let mut targets = if geometry { sample_lighting::geometry_targets().to_vec() } else if samples { VoxelRenderer::history_targets(None).to_vec() } else { VoxelRenderer::hdr_targets().to_vec() };
    if wireframe {
        targets[0].as_mut().unwrap().blend = Some(wgpu::BlendState::ALPHA_BLENDING);
    }
    let mut depth = depth_state(wgpu::CompareFunction::GreaterEqual);
    depth.depth_write_enabled = !wireframe;
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fragment), layout: Some(layout),
        vertex: wgpu::VertexState { module: shader, entry_point: Some(if samples { "vs_particle_samples" } else { "vs_particle" }), buffers: &[],
            compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState { module: shader, entry_point: Some(fragment),
            targets: &targets, compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() } }),
        primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
        depth_stencil: Some(depth),
        multisample: Default::default(), multiview: None, cache,
    })
}

/// Viewpoint in world voxel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub position: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
    /// Vertical field of view, radians.
    pub fov_y: f32,
}

/// Sun shadows of the world, buildings and flying voxels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ShadowMode {
    /// One sun ray per pixel.
    #[default]
    #[serde(alias = "Soft")]
    Hard,
    /// No sun rays: every surface facing the sun is lit.
    Off,
}

impl ShadowMode {
    /// `frame.params.w` in common.wgsl: 0 hard, -1 off.
    fn shader_value(self) -> f32 {
        match self {
            Self::Hard => 0.0,
            Self::Off => -1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ProgressiveView {
    camera: Camera,
    internal: (u32, u32),
    block: u32,
    debug_flags: u32,
    shadows: ShadowMode,
    /// Sun direction and intensity; tracked only while accumulating samples.
    lighting: Vec4,
    /// Bumped when voxels or flights changed; tracked only while accumulating samples.
    world_revision: u32,
}

/// `VoxelRenderer::progressive` value for GPU-budgeted sparse samples with temporal accumulation.
pub const PROGRESSIVE_SAMPLES: u32 = 0;
/// Debug-flag bit telling the shaders that frames are accumulated samples.
const ACCUMULATE_FLAG: u32 = 4;
/// Debug-flag bit for the experimental smooth voxel surfaces (common.wgsl SMOOTH_VOXELS).
const SMOOTH_FLAG: u32 = 8;
const WIREFRAME_FLAG: u32 = 16;
/// Samples averaged equally before the history becomes an exponential moving average.
/// Rgba16Float cannot hold much smaller blend weights.
const SAMPLE_WINDOW: u32 = 128;
/// Sample counter wrap; the counter feeds the shader's jitter sequence and stays exact in f32.
const SAMPLE_WRAP: u32 = 1 << 16;

/// History tolerance for camera pose: voxels, and radians (0.1 degree).
const VIEW_POSITION_EPS: f32 = 0.1;
const VIEW_DIRECTION_EPS: f32 = 0.1 * std::f32::consts::PI / 180.0;

impl ProgressiveView {
    fn matches(&self, other: &Self) -> bool {
        // The camera is compared to one decimal: 0.1 voxel (5 mm) and 0.1 degree. Float
        // roundoff and sub-step contact jitter fall below it. The stored reference changes
        // only when history is invalidated, so slow real motion still accumulates into a reset.
        let position_epsilon = (self.camera.position.abs().max(other.camera.position.abs())
            * f32::EPSILON)
            .max(Vec3::splat(VIEW_POSITION_EPS));
        (self.camera.position - other.camera.position).abs().cmple(position_epsilon).all()
            && self.camera.forward.abs_diff_eq(other.camera.forward, VIEW_DIRECTION_EPS)
            && self.camera.up.abs_diff_eq(other.camera.up, VIEW_DIRECTION_EPS)
            && self.camera.fov_y == other.camera.fov_y
            && self.internal == other.internal
            && self.block == other.block
            && self.debug_flags == other.debug_flags
            && self.shadows == other.shadows
            && self.lighting.truncate().abs_diff_eq(other.lighting.truncate(), VIEW_DIRECTION_EPS)
            && (self.lighting.w - other.lighting.w).abs() <= 1e-3
            && self.world_revision == other.world_revision
    }
}

/// Screen tile edge for the full-resolution trace of edited voxels, internal pixels.
const EDIT_TILE: u32 = 32;

/// Scissor rects (x, y, width, height) in internal pixels covering the edited 8³ chunks of
/// each (region, chunk mask), grown by one voxel for smoothed normals and AO. Rows of marked
/// tiles become runs, so the draw count stays bounded by the screen size, not the edit count.
fn edit_rects(
    edits: &[(usize, u64)],
    dims: u32,
    camera: Vec3,
    view_proj: Mat4,
    internal: (u32, u32),
) -> Vec<[u32; 4]> {
    let (w, h) = internal;
    let full = vec![[0, 0, w, h]];
    let (tw, th) = (w.div_ceil(EDIT_TILE), h.div_ceil(EDIT_TILE));
    let mut tiles = vec![false; (tw * th) as usize];
    let n = dims as i32;
    let mut marked = 0;
    for &(region, mask) in edits {
        let r = region as i32;
        let origin = IVec3::new(r % n, r / n % n, r / (n * n)) * CHUNK_SIZE;
        for b in (0..64).filter(|b| mask >> b & 1 != 0) {
            let min = (origin + IVec3::new(b % 4, b / 4 % 4, b / 16) * 8).as_vec3() - 1.0 - camera;
            let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
            let mut behind = 0;
            for corner in 0..8 {
                let offset = Vec3::new((corner & 1) as f32, (corner >> 1 & 1) as f32, (corner >> 2) as f32) * 10.0;
                let clip = view_proj * (min + offset).extend(1.0);
                if clip.w <= NEAR {
                    behind += 1;
                    continue;
                }
                let ndc = Vec2::new(clip.x, clip.y) / clip.w;
                lo = lo.min(ndc);
                hi = hi.max(ndc);
            }
            match behind {
                0 => {}
                8 => continue,
                // Straddles the camera plane: the projection is unbounded.
                _ => return full,
            }
            if hi.x < -1.0 || hi.y < -1.0 || lo.x > 1.0 || lo.y > 1.0 {
                continue;
            }
            // NDC y points up, pixel rows down (see pixel_ray in common.wgsl).
            let tile = |v: f32, size: u32, tiles: u32| {
                ((v.clamp(-1.0, 1.0) * 0.5 + 0.5) * size as f32 / EDIT_TILE as f32).min(tiles as f32 - 1.0) as u32
            };
            let (x0, x1) = (tile(lo.x, w, tw), tile(hi.x, w, tw));
            let (y0, y1) = (tile(-hi.y, h, th), tile(-lo.y, h, th));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let t = &mut tiles[(y * tw + x) as usize];
                    marked += !*t as usize;
                    *t = true;
                }
            }
        }
    }
    if marked == tiles.len() {
        return full;
    }
    let mut rects = Vec::new();
    for y in 0..th {
        let mut x = 0;
        while x < tw {
            if !tiles[(y * tw + x) as usize] {
                x += 1;
                continue;
            }
            let start = x;
            while x < tw && tiles[(y * tw + x) as usize] {
                x += 1;
            }
            let (px, py) = (start * EDIT_TILE, y * EDIT_TILE);
            rects.push([px, py, (x * EDIT_TILE).min(w) - px, (py + EDIT_TILE).min(h) - py]);
        }
    }
    rects
}

/// Oriented ghost box shown while placing a machine, world voxel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct PreviewBox {
    pub center: Vec3,
    pub half_extents: Vec3,
    pub rotation: Quat,
    /// Placement allowed (blue) or blocked (red).
    pub valid: bool,
    /// Shape of the building represented by the ghost.
    pub kind: PreviewKind,
    /// Placement centres in the ghost's local frame, with each half-height in w.
    pub parts: [[f32; 4]; 64],
}

/// Building types represented in the placement shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PreviewKind { Block = 0, Conveyor = 1, Drill = 2, HoverDrill = 3, Elevator = 4, Generator = 5 }

/// One oriented box drawn by the object pass (building block, belt segment, belt item).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ObjectInstance {
    pub center: [f32; 3],
    /// Edge of the block grid drawn on the faces, voxels; 0 for plain boxes.
    pub block: f32,
    pub half_extents: [f32; 3],
    pub material: u32,
    /// Quaternion (x, y, z, w).
    pub rotation: [f32; 4],
}

/// Per-frame scene inputs besides the camera.
#[derive(Clone, Copy, Debug)]
pub struct SceneParams {
    /// Camera-attached suit helmet.
    pub helmet_visible: bool,
    pub flashlight: bool,
    /// Unit vector towards the sun.
    pub sun_dir: Vec3,
    pub sun_intensity: f32,
    /// Fraction of the sun disk visible from the camera (0..1); scales lens glare.
    pub sun_visibility: f32,
    /// Unit vector towards Earth.
    pub earth_dir: Vec3,
    /// Earth angular radius, radians.
    pub earth_radius: f32,
    /// Earth rotation angle around its axis, radians.
    pub earth_rotation: f32,
    /// Voxel to outline under the crosshair.
    pub highlight: Option<IVec3>,
    /// Placement ghost.
    pub preview: Option<PreviewBox>,
    /// Tint chunks flagged via [`VoxelRenderer::set_flagged_chunks`].
    pub show_flagged_chunks: bool,
    /// Seconds since start, for animated effects.
    pub time: f32,
    /// Fraction (0..1) of the current simulation tick that has elapsed; positions in-flight
    /// voxels between ticks.
    pub tick_alpha: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    cam_fwd: [f32; 4],
    sun_dir: [f32; 4],
    earth_dir: [f32; 4],
    earth_x: [f32; 4],
    earth_y: [f32; 4],
    world: [f32; 4],
    resolution: [f32; 4],
    highlight: [i32; 4],
    /// xyz centre, w = 0 hidden / 1 valid / 2 blocked.
    preview_center: [f32; 4],
    /// Unit box axes in xyz, half extent in w.
    preview_x: [f32; 4],
    preview_y: [f32; 4],
    preview_z: [f32; 4],
    preview_parts: [[f32; 4]; 64],
    /// Near plane (voxels), internal/output resolution x and y, shadow mode (-1 off, 0 hard).
    params: [f32; 4],
    /// xyz reserved; w shadow reach in world voxels.
    lod_distances: [f32; 4],
    /// Minimum/maximum terrain height, height-map face resolution, surface material.
    terrain: [f32; 4],
    dims: [u32; 4],
    /// x = tick alpha, y = progressive block edge (1 = off), z = block phase, w = view stamp.
    anim: [f32; 4],
    samples: [u32; 4],
    clip_levels: [ClipLevel; CLIP_LEVELS],
    previous_view_proj: [[f32; 4]; 4],
    previous_cam_pos: [f32; 4],
    history_state: [u32; 4],
    /// Fog start, extinction per voxel, outer radius, scale height (world voxels).
    fog: [f32; 4],
    fog_color: [f32; 4],
    /// x = first-person helmet visibility; remaining lanes reserved.
    helmet: [f32; 4],
}

/// One in-flight voxel as the particle shader reads it (48 bytes, matches `Flight` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuFlight {
    from: [f32; 3],
    material: u32,
    to: [f32; 3],
    age: f32,
    _pad: [f32; 3],
    duration: f32,
}

const MAX_DUST_PUFFS: usize = 512;
const DUST_LIFETIME: f32 = 0.75;

/// Render-only dust; material accounting and voxel destinations are never modified.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDust {
    center: [f32; 3],
    material: u32,
    born: f32,
    seed: f32,
    _pad: [f32; 2],
}

fn emit_dust(puffs: &mut Vec<GpuDust>, flights: &[vi_world::Flight], materials: &MaterialRegistry, time: f32) {
    // Sparse emission, capped independently of flight count. Long flights emit only at launch.
    let stride = flights.len().div_ceil(16).max(16);
    for (i, flight) in flights.iter().enumerate().step_by(stride) {
        if flight.age != 0 || !materials.is_granular(flight.material)
            || flight.from.distance_squared(flight.to) < 0.01 { continue; }
        if puffs.len() >= MAX_DUST_PUFFS { break; }
        puffs.push(GpuDust {
            center: (flight.from.lerp(flight.to, 0.3) + Vec3::splat(0.5)).to_array(),
            material: flight.material as u32,
            born: time,
            seed: ((i as u32).wrapping_mul(2654435761) % 1024) as f32 / 1024.0,
            _pad: [0.0; 2],
        });
    }
}

/// Conservative sphere/frustum test, followed by front-to-back ordering. Storage and
/// simulation chunks do not participate in this: every building box has its own bounds.
fn visible_objects(
    objects: &[ObjectInstance],
    position: Vec3,
    view_proj: Mat4,
) -> (Vec<ObjectInstance>, u32) {
    let rows = view_proj.transpose();
    // Infinite reversed-Z projection has no finite far plane.
    let planes = [
        rows.w_axis + rows.x_axis,
        rows.w_axis - rows.x_axis,
        rows.w_axis + rows.y_axis,
        rows.w_axis - rows.y_axis,
        rows.w_axis - rows.z_axis,
    ];
    let planes = planes.map(|p| p / p.truncate().length());
    let mut outside = Vec::new();
    let mut inside = Vec::new();
    for &object in objects {
        let center = Vec3::from_array(object.center) - position;
        let half = Vec3::from_array(object.half_extents);
        let radius = half.length();
        if planes
            .iter()
            .any(|p| p.dot(center.extend(1.0)) < -radius - NEAR)
        {
            continue;
        }
        let local_camera = Quat::from_array(object.rotation).conjugate() * -center;
        // No face of a box containing the camera is front-facing. Do not draw its
        // interior, even in noclip; keep the near-plane fallback only for outside views.
        if local_camera.abs().cmple(half).all() { continue; }
        if local_camera.abs().cmple(half + Vec3::splat(NEAR)).all() {
            // Near-plane intersections retain the full box.
            inside.push(object);
        } else {
            let mut packed = object;
            let side = (local_camera.x >= 0.0) as u32
                | (((local_camera.y >= 0.0) as u32) << 1)
                | (((local_camera.z >= 0.0) as u32) << 2);
            packed.material |= side << 8;
            outside.push((center.length_squared(), packed));
        }
    }
    outside.sort_by(|a, b| a.0.total_cmp(&b.0));
    let count = outside.len() as u32;
    let mut visible: Vec<_> = outside.into_iter().map(|(_, object)| object).collect();
    visible.extend(inside);
    (visible, count)
}

/// GPU time spent in each pass of the last measured frame, milliseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct PassTimes {
    pub cache: f32,
    pub gi: f32,
    pub smooth: f32,
    pub clipmaps: f32,
    pub world: f32,
    pub objects: f32,
    pub composite: f32,
    pub vortex: f32,
    /// Near raster pass (0 when disabled).
    pub raster: f32,
    /// Near mesh build of the last frame that rebuilt it.
    pub mesh: f32,
}

/// Timestamp queries around the passes (two per pass).
struct GpuTimer {
    queries: wgpu::QuerySet,
    query_resolve: wgpu::Buffer,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    written: std::cell::Cell<u32>,
    /// Nanoseconds per timestamp tick.
    period: f32,
}

const TIMESTAMPS: u32 = 24;
const TIMED_PASSES: u32 = TIMESTAMPS / 2;
const TIMER_PAIR_BYTES: u64 = 2 * wgpu::QUERY_SIZE as u64;

// Each resolve destination must be 256-byte aligned. Keep a separate packed copy for
// readback and SampleBudget, whose timestamp indices must not change.
fn timer_resolves(mask: u32) -> impl Iterator<Item = (std::ops::Range<u32>, u64, u64)> {
    (0..TIMED_PASSES).filter(move |pass| mask & (1 << pass) != 0).map(|pass| {
        (pass * 2..pass * 2 + 2,
         pass as u64 * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT,
         pass as u64 * TIMER_PAIR_BYTES)
    })
}

impl GpuTimer {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let size = TIMESTAMPS as u64 * 8;
        Some(Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("pass timers"),
                ty: wgpu::QueryType::Timestamp,
                count: TIMESTAMPS,
            }),
            query_resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("aligned timer resolve"),
                size: TIMED_PASSES as u64 * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("packed timer results"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timer readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            period: queue.get_timestamp_period(),
            written: std::cell::Cell::new(0),
        })
    }

    fn writes(&self, pass: u32) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.mark_written(pass);
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(pass * 2),
            end_of_pass_write_index: Some(pass * 2 + 1),
        })
    }

    fn compute_writes(&self, pass: u32) -> wgpu::ComputePassTimestampWrites<'_> {
        self.mark_written(pass);
        wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(pass * 2),
            end_of_pass_write_index: Some(pass * 2 + 1),
        }
    }

    fn mark_written(&self, pass: u32) {
        assert!(pass < TIMED_PASSES);
        self.written.set(self.written.get() | (1 << pass));
    }

    fn resolve_written(&self, encoder: &mut wgpu::CommandEncoder) {
        // wgpu 25 does not track query initialization. Its Vulkan backend resolves with
        // WAIT, so resolving an omitted pass can hang and lose the device depending on
        // the driver. Resolve only timestamps recorded in this frame, including startup
        // and debug modes. Clear skipped results to avoid stale timings after a mode switch.
        encoder.clear_buffer(&self.resolve, 0, None);
        for (queries, aligned, packed) in timer_resolves(self.written.replace(0)) {
            encoder.resolve_query_set(&self.queries, queries, &self.query_resolve, aligned);
            encoder.copy_buffer_to_buffer(&self.query_resolve, aligned, &self.resolve, packed, TIMER_PAIR_BYTES);
        }
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, self.resolve.size());
    }
}

/// Size-dependent render targets.
struct Targets {
    size: (u32, u32),
    hdr: wgpu::TextureView,
    depth: wgpu::TextureView,
    composite_group: wgpu::BindGroup,
    /// Progressive mode: traced pixels persist here between frames.
    history_color: wgpu::TextureView,
    history_aux: wgpu::TextureView,
    fill_group: wgpu::BindGroup,
    /// Progressive mode: this frame's samples, one per block, sized for 2x2 blocks.
    sample_color: wgpu::TextureView,
    sample_aux: wgpu::TextureView,
    sample_depth: wgpu::TextureView,
    merge_group: wgpu::BindGroup,
    /// Near raster pass output and its reader for the hybrid world pass.
    raster_ids: wgpu::TextureView,
    hybrid_group: wgpu::BindGroup,
    /// Scene depth for the smoke pass, which draws over `hdr` without a depth attachment.
    smoke_group: wgpu::BindGroup,
}

#[derive(Default)]
struct PreparedModePipelines {
    smooth_enabled: bool,
    smooth_update: Option<wgpu::ComputePipeline>,
    full_world: Option<wgpu::RenderPipeline>,
    smooth_world: Option<wgpu::RenderPipeline>,
    smooth_fast: Option<wgpu::RenderPipeline>,
    progressive: Option<wgpu::RenderPipeline>,
    direct: Option<wgpu::RenderPipeline>,
    samples: Option<wgpu::RenderPipeline>,
    samples_merge: Option<wgpu::RenderPipeline>,
    merge: Option<wgpu::RenderPipeline>,
    fill: Option<wgpu::RenderPipeline>,
    hybrid: Option<wgpu::RenderPipeline>,
    raster: Option<wgpu::RenderPipeline>,
    near_compute: Option<(wgpu::ComputePipeline, wgpu::ComputePipeline)>,
    sample_scene: Option<ScenePipelines>,
    geometry_world: Option<wgpu::RenderPipeline>,
    geometry_scene: Option<ScenePipelines>,
    smoke: Option<wgpu::RenderPipeline>,
    light_trace: Option<wgpu::RenderPipeline>,
    light_history: Option<wgpu::RenderPipeline>,
    light_compose: Option<wgpu::RenderPipeline>,
}

#[derive(Default)]
struct CachedTraces {
    samples: Option<wgpu::RenderPipeline>,
    progressive: Option<wgpu::RenderPipeline>,
    direct: Option<wgpu::RenderPipeline>,
    geometry: Option<wgpu::RenderPipeline>,
}

struct WireframePipelines {
    terrain: wgpu::RenderPipeline,
    scene: ScenePipelines,
}

struct ScenePipelines {
    objects: wgpu::RenderPipeline,
    inside: wgpu::RenderPipeline,
    particles: wgpu::RenderPipeline,
}

/// Renders a frame in three passes: the voxel world raymarched into an HDR target with depth,
/// buildings rasterized on top with depth testing, and a composite pass that tone maps and
/// adds display-space effects into the output view.
pub struct VoxelRenderer {
    cached_renderer: Option<crate::cached::CachedRenderer>,
    pub gi: bool,
    clipmaps: Clipmaps,
    /// Blurred occupancy near the camera for `smooth_voxels`; idle while that mode is off.
    smooth_volume: SmoothVolume,
    sky_pipeline: wgpu::RenderPipeline,
    world_pipeline: wgpu::RenderPipeline,
    full_world_pipeline: Option<wgpu::RenderPipeline>,
    smooth_world_pipeline: Option<wgpu::RenderPipeline>,
    smooth_fast_pipeline: Option<wgpu::RenderPipeline>,
    history_seed_pipeline: wgpu::RenderPipeline,
    world_progressive_pipeline: Option<wgpu::RenderPipeline>,
    /// Progressive mode: traces every pixel of screen tiles covering edited voxels.
    world_direct_pipeline: Option<wgpu::RenderPipeline>,
    /// Samples mode: full-resolution trace blended into the history as a running average.
    world_samples_pipeline: Option<wgpu::RenderPipeline>,
    /// Split-lighting Samples: buildings and flights into the full-resolution surface buffers.
    /// The world variant lives in `cached_traces[smooth].geometry`.
    geometry_scene: Option<ScenePipelines>,
    light_trace_pipeline: Option<wgpu::RenderPipeline>,
    light_history_pipeline: Option<wgpu::RenderPipeline>,
    light_compose_pipeline: Option<wgpu::RenderPipeline>,
    lighting_layouts: LightLayouts,
    sample_lighting: Option<SampleLighting>,
    world_samples_merge_pipeline: Option<wgpu::RenderPipeline>,
    world_merge_pipeline: Option<wgpu::RenderPipeline>,
    world_fill_pipeline: Option<wgpu::RenderPipeline>,
    world_hybrid_pipeline: Option<wgpu::RenderPipeline>,
    raster_pipeline: Option<wgpu::RenderPipeline>,
    world_shader: wgpu::ShaderModule,
    pipeline_cache: Option<std::sync::Arc<crate::ShaderCache>>,
    smooth_shader_source: String,
    scene_pipeline_layout: wgpu::PipelineLayout,
    fill_pipeline_layout: wgpu::PipelineLayout,
    hybrid_pipeline_layout: wgpu::PipelineLayout,
    raster_pipeline_layout: wgpu::PipelineLayout,
    samples_pipeline_smooth: Option<bool>,
    progressive_pipeline_smooth: Option<bool>,
    cached_traces: [CachedTraces; 2],
    pending_mode_pipelines: Option<std::sync::mpsc::Receiver<PreparedModePipelines>>,
    near_raster: NearRaster,
    fill_layout: wgpu::BindGroupLayout,
    wire_pipelines: Option<WireframePipelines>,
    /// Triangle diagnostic, independent of normal render and lighting settings.
    pub wireframe: bool,
    object_pipeline: wgpu::RenderPipeline,
    object_inside_pipeline: wgpu::RenderPipeline,
    marker_visible_pipeline: wgpu::RenderPipeline,
    marker_occluded_pipeline: wgpu::RenderPipeline,
    particle_pipeline: wgpu::RenderPipeline,
    full_scene_pipelines: Option<ScenePipelines>,
    pending_scene_pipelines: Option<std::sync::mpsc::Receiver<ScenePipelines>>,
    sample_scene: Option<ScenePipelines>,
    object_shader: wgpu::ShaderModule,
    particle_shader: wgpu::ShaderModule,
    composite_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    composite_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    source_layout: wgpu::BindGroupLayout,
    source_group: wgpu::BindGroup,
    bound_generation: u64,
    uniforms: wgpu::Buffer,
    materials: wgpu::Buffer,
    flags: wgpu::Buffer,
    flag_words: Vec<u32>,
    height_view: wgpu::TextureView,
    terrain: [f32; 4],
    feedback: wgpu::Buffer,
    feedback_readback: wgpu::Buffer,
    feedback_map: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    feedback_pending: bool,
    focus: Vec3,
    instances: wgpu::Buffer,
    instance_count: u32,
    outside_count: u32,
    marker_count: u32,
    objects: Vec<ObjectInstance>,
    models: Option<crate::model_gpu::ModelRenderer>,
    vortices: Option<crate::vortex::VortexRenderer>,
    vortex_inputs: Vec<crate::VacuumVortex>,
    vortex_settings: crate::VortexSettings,
    pub model_pbr: crate::ModelPbrSettings,
    objects_dirty: bool,
    object_view: Option<[f32; 19]>,
    feedback_frame: u32,
    targets: Option<Targets>,
    timer: Option<GpuTimer>,
    sample_budget: SampleBudget,
    sample_cursor: u32,
    last_samples_seeded: bool,
    sample_object_reference: Vec<ObjectInstance>,
    gpu_world: GpuWorld,
    center: Vec3,
    radius: f32,
    world_visible: bool,
    particles: wgpu::Buffer,
    flight_version: u64,
    particle_count: u32,
    /// Internal resolution of the world and object passes relative to the output, 0.25..1.
    /// Raymarching cost scales with pixel count; composite upsamples to the output size.
    pub render_scale: f32,
    /// Progressive world tracing: block edge 2 or 4 traces one pixel per block each frame;
    /// 1 traces every pixel. A still view converges to the full image after edge² frames.
    /// [`PROGRESSIVE_SAMPLES`] traces a GPU-budgeted batch of pixels each frame and averages
    /// successive sweeps while the view stays still.
    pub progressive: u32,
    /// Sun shadow quality, regardless of resolution or progressive mode.
    pub shadows: ShadowMode,
    /// Debug view of primary ray classes and traversal cost instead of the shaded world.
    pub ray_cost: bool,
    /// Primary hits within this many world voxels are rasterized from 32-bit faces instead
    /// of traced; 0 traces everything. Progressive mode always traces.
    pub raster_near: f32,
    /// Experimental: draw only the smoothed occupancy surface; never fall back to voxel faces.
    pub smooth_voxels: bool,
    /// Full-resolution surfaces and independently accumulated sun visibility for Samples.
    /// The legacy sparse colour path remains only for diagnostic comparisons.
    pub samples_split_lighting: bool,
    /// Additional light dust; never replaces opaque voxel flights and is independent of Smooth.
    pub dust: bool,
    pub fog_distance_m: f32,
    pub fog_density: f32,
    pub fog_color: [f32; 3],
    dust_puffs: Vec<GpuDust>,
    dust_buffer: wgpu::Buffer,
    smoke_pipeline: Option<wgpu::RenderPipeline>,
    smoke_layout: wgpu::BindGroupLayout,
    smoke_pipeline_layout: wgpu::PipelineLayout,
    progressive_phase: u32,
    progressive_stamp: u32,
    /// Counts world uploads and flight changes so accumulated samples never outlive their scene.
    world_revision: u32,
    seen_flight_version: u64,
    /// Everything that invalidates the history: camera, internal size, mode and debug flags.
    progressive_key: Option<ProgressiveView>,
}

/// Lowest accepted `render_scale`; below it the upsampled image loses voxel-scale shapes.
pub const MIN_RENDER_SCALE: f32 = 0.25;

impl VoxelRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        world: &World,
    ) -> Self {
        Self::new_cached(device, queue, format, world, None)
    }

    pub fn new_cached(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        world: &World,
        pipeline_cache: Option<std::sync::Arc<crate::ShaderCache>>,
    ) -> Self {
        let cache_ref = pipeline_cache.as_ref().map(|cache| &cache.pipeline);
        let renderer_startup = std::time::Instant::now();
        let gpu_world_started = std::time::Instant::now();
        let gpu_world = GpuWorld::new(device, queue, world);
        log::info!(
            "renderer startup: voxel GPU buffers ready in {:.2}s",
            gpu_world_started.elapsed().as_secs_f32()
        );
        let (height_view, terrain) = create_height_texture(device, queue, world);
        let feedback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("visible chunks"),
            size: (FEEDBACK_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let feedback_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("visible chunk readback"),
            size: feedback.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let materials = create_material_buffer(device, world.materials());
        let flag_words = vec![0u32; FEEDBACK_WORDS];
        let flags = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("chunk flags"),
            size: (flag_words.len() * 4).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instances = create_instance_buffer(device, 256);
        let particles = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("flights"),
            size: (MAX_PARTICLES * std::mem::size_of::<GpuFlight>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dust_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dust puffs"),
            size: (MAX_DUST_PUFFS * std::mem::size_of::<GpuDust>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let stages =
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE;
        let storage = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let mut layout_entries = vec![
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: stages,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            storage(1, stages),
            storage(2, stages),
            storage(3, stages),
            storage(4, stages),
            storage(5, stages),
            storage(6, stages),
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: stages,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
        ];
        let source_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clipmap source world"),
            entries: &layout_entries,
        });
        layout_entries.extend([
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            storage(11, wgpu::ShaderStages::VERTEX),
            wgpu::BindGroupLayoutEntry {
                binding: 12,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
        ]);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel layout"),
            entries: &layout_entries,
        });
        let clipmaps_started = std::time::Instant::now();
        let clipmaps = Clipmaps::new(device, &source_layout, cache_ref);
        log::info!(
            "renderer startup: clipmap resources ready in {:.2}s",
            clipmaps_started.elapsed().as_secs_f32()
        );
        let smooth_volume_started = std::time::Instant::now();
        let smooth_volume = SmoothVolume::new(device, &source_layout);
        log::info!(
            "renderer startup: smooth-volume resources ready in {:.2}s",
            smooth_volume_started.elapsed().as_secs_f32()
        );
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });

        let history_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let fill_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("progressive history layout"),
            entries: &[history_entry(0), history_entry(1)],
        });

        let common = include_str!("shaders/common.wgsl");
        let module = |label: &str, pass: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(
                    format!(
                        "const BUILDING_GRID_INV: f32 = {:?};\n{common}\n{pass}",
                        vi_core::units::BUILDING_BLOCK_VOXELS.recip(),
                    )
                    .into(),
                ),
            })
        };
        let world_pass = format!(
            "{}\n{}",
            include_str!("shaders/raster.wgsl"),
            include_str!("shaders/world.wgsl")
        );
        let base_world_pass = strip_shader_region(
            &strip_shader_region(
                &strip_shader_region(&world_pass, "// @smooth-voxel-fast-normal-start", "// @smooth-voxel-fast-normal-end"),
                "// @smooth-voxel-normal-start",
                "// @smooth-voxel-normal-end",
            ),
            "// @smooth-voxel-ao-start",
            "// @smooth-voxel-ao-end",
        );
        let base_common = strip_shader_region(
            &strip_shader_region(
                &strip_shader_region(common, "// @smooth-voxel-functions-start", "// @smooth-voxel-functions-end"),
                "// @smooth-voxel-surface-start", "// @smooth-voxel-surface-end",
            ),
            "// @smooth-voxel-shadow-start", "// @smooth-voxel-shadow-end",
        );
        let smooth_world_pass = world_pass.replace(
            "// @smooth-voxel-dispatch",
            "smoothed = smooth_voxels();",
        );
        let shader_modules_started = std::time::Instant::now();
        let world_shader =
            create_world_shader_module(device, "world pass", &base_common, &base_world_pass);
        let object_shader = module("object pass", include_str!("shaders/objects.wgsl"));
        let particle_shader = module("particle pass", include_str!("shaders/particles.wgsl"));
        let composite_shader = module("composite pass", include_str!("shaders/composite.wgsl"));
        log::info!(
            "renderer startup: base shader modules ready in {:.2}s",
            shader_modules_started.elapsed().as_secs_f32()
        );

        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let lighting_layouts = LightLayouts::new(device, &layout);
        let composite_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("composite pipeline layout"),
                bind_group_layouts: &[&layout, &composite_layout],
                push_constant_ranges: &[],
            });
        let depth_state = |compare| {
            Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: compare,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            })
        };
        let hdr_target = [Some(wgpu::ColorTargetState {
            format: HDR_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky background"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_shader,
                entry_point: Some("fs_sky"),
                targets: &hdr_target,
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: depth_state(wgpu::CompareFunction::Always),
            multisample: Default::default(),
            multiview: None,
            cache: cache_ref,
        });

        let world_pipeline_started = std::time::Instant::now();
        let world_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("world pass"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_shader,
                entry_point: Some("fs_world_fast"),
                targets: &hdr_target,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_state(wgpu::CompareFunction::Always),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: cache_ref,
        });
        log::info!(
            "renderer startup: base world pipeline ready in {:.2}s",
            world_pipeline_started.elapsed().as_secs_f32()
        );

        let fill_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("progressive fill layout"),
            bind_group_layouts: &[&layout, &fill_layout],
            push_constant_ranges: &[],
        });

        let smoke_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("smoke scene depth"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }, storage(1, wgpu::ShaderStages::VERTEX)],
        });
        let smoke_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("smoke layout"),
            bind_group_layouts: &[&layout, &smoke_layout],
            push_constant_ranges: &[],
        });
        let near_raster = NearRaster::new(device, &source_layout, world.materials());
        let hybrid_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hybrid world layout"),
            bind_group_layouts: &[&layout, &near_raster.hybrid_layout],
            push_constant_ranges: &[],
        });
        let raster_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("near raster layout"),
            bind_group_layouts: &[&layout, &near_raster.geometry_layout],
            push_constant_ranges: &[],
        });

        let object_inside_pipeline = make_object_pipeline(device, &object_shader, &scene_layout,
            "vs_object_inside", "fs_object_fast", None, cache_ref);
        let object_pipeline = make_object_pipeline(device, &object_shader, &scene_layout,
            "vs_object", "fs_object_fast", Some(wgpu::Face::Back), cache_ref);
        let marker_visible_pipeline = make_object_pipeline(device, &object_shader, &scene_layout, "vs_object_inside", "fs_marker_visible", None, cache_ref);
        let marker_occluded_pipeline = make_object_pipeline(device, &object_shader, &scene_layout, "vs_object_inside", "fs_marker_occluded", None, cache_ref);
        let particle_pipeline = make_particle_pipeline(device, &particle_shader, &scene_layout, "fs_particle_fast", cache_ref);
        let scene_object_shader = object_shader.clone();
        let scene_particle_shader = particle_shader.clone();
        let pending_scene_pipelines = {
            let pipeline_cache = pipeline_cache.clone();
            let device = device.clone();
            let scene_layout = scene_layout.clone();
            let (sender, receiver) = std::sync::mpsc::channel();
            match crate::spawn_pipeline("scene-shadow-pipelines", move || {
                let cache_ref = pipeline_cache.as_ref().map(|cache| &cache.pipeline);
                let stage = crate::ShaderCache::stage(&pipeline_cache, "shadowed buildings and flights");
                let pipelines = ScenePipelines {
                    inside: make_object_pipeline(&device, &object_shader, &scene_layout,
                        "vs_object_inside", "fs_object", None, cache_ref),
                    objects: make_object_pipeline(&device, &object_shader, &scene_layout,
                        "vs_object", "fs_object", Some(wgpu::Face::Back), cache_ref),
                    particles: make_particle_pipeline(&device, &particle_shader, &scene_layout, "fs_particle", cache_ref),
                };
                drop(stage);
                let _ = sender.send(pipelines);
            }) {
                Ok(_) => Some(receiver),
                Err(error) => { log::warn!("could not prepare scene shadows: {error}"); None }
            }
        };

        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("composite pass"),
            layout: Some(&composite_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &composite_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &composite_shader,
                entry_point: Some("fs_composite"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: cache_ref,
        });
        let history_seed_shader = module("full-resolution history seed", include_str!("shaders/history_seed.wgsl"));
        let history_seed_pipeline = Self::make_world_mode_pipeline(
            device, &history_seed_shader, &composite_pipeline_layout, "full-resolution history seed",
            "vs_fullscreen", "fs_history_seed", &Self::history_targets(None), None, false, cache_ref,
        );

        let source_group = Self::make_bind_group(
            device,
            &source_layout,
            &uniforms,
            &gpu_world,
            &materials,
            &flags,
            &feedback,
            &height_view,
            None,
            None,
        );
        let bind_group = Self::make_bind_group(
            device,
            &layout,
            &uniforms,
            &gpu_world,
            &materials,
            &flags,
            &feedback,
            &height_view,
            Some(&particles),
            Some((&clipmaps, &smooth_volume)),
        );
        log::info!(
            "renderer startup: renderer construction took {:.2}s",
            renderer_startup.elapsed().as_secs_f32()
        );
        Self {
            cached_renderer: None, gi: false,
            clipmaps,
            smooth_volume,
            sky_pipeline,
            source_layout,
            source_group,
            world_pipeline,
            full_world_pipeline: None,
            smooth_world_pipeline: None,
            smooth_fast_pipeline: None,
            history_seed_pipeline,
            world_progressive_pipeline: None,
            world_direct_pipeline: None,
            world_samples_pipeline: None,
            geometry_scene: None,
            light_trace_pipeline: None,
            light_history_pipeline: None,
            light_compose_pipeline: None,
            lighting_layouts,
            sample_lighting: None,
            world_samples_merge_pipeline: None,
            world_merge_pipeline: None,
            world_fill_pipeline: None,
            world_hybrid_pipeline: None,
            raster_pipeline: None,
            world_shader,
            pipeline_cache,
            smooth_shader_source: smooth_world_pass,
            scene_pipeline_layout: scene_layout,
            fill_pipeline_layout,
            hybrid_pipeline_layout,
            raster_pipeline_layout,
            samples_pipeline_smooth: None,
            progressive_pipeline_smooth: None,
            cached_traces: Default::default(),
            pending_mode_pipelines: None,
            near_raster,
            fill_layout,
            wire_pipelines: None,
            wireframe: false,
            object_pipeline,
            object_inside_pipeline,
            marker_visible_pipeline,
            marker_occluded_pipeline,
            particle_pipeline,
            full_scene_pipelines: None,
            pending_scene_pipelines,
            sample_scene: None,
            object_shader: scene_object_shader,
            particle_shader: scene_particle_shader,
            composite_pipeline,
            layout,
            composite_layout,
            bind_group,
            bound_generation: gpu_world.generation,
            uniforms,
            materials,
            flags,
            flag_words,
            height_view,
            terrain,
            feedback,
            feedback_readback,
            feedback_map: None,
            feedback_pending: false,
            focus: world.center(),
            instances,
            instance_count: 0,
            outside_count: 0,
            marker_count: 0,
            objects: Vec::new(),
            models: None,
            vortices: None,
            vortex_inputs: Vec::new(),
            vortex_settings: Default::default(),
            model_pbr: Default::default(),
            objects_dirty: true,
            object_view: None,
            feedback_frame: 0,
            targets: None,
            timer: GpuTimer::new(device, queue),
            sample_budget: SampleBudget::new(device, TIMESTAMPS),
            sample_cursor: 0,
            last_samples_seeded: false,
            sample_object_reference: Vec::new(),
            gpu_world,
            center: world.center(),
            radius: world.radius(),
            world_visible: true,
            render_scale: 1.0,
            progressive: 1,
            shadows: ShadowMode::Hard,
            ray_cost: false,
            raster_near: 0.0,
            smooth_voxels: false,
            samples_split_lighting: true,
            dust: true,
            fog_distance_m: moon_fog_distance_m(world.radius()),
            fog_density: 0.020,
            fog_color: [0.564712, 0.715694, 0.822786],
            dust_puffs: Vec::new(),
            dust_buffer,
            smoke_pipeline: None,
            smoke_layout,
            smoke_pipeline_layout,
            progressive_phase: 0,
            progressive_stamp: 0,
            world_revision: 0,
            seen_flight_version: 0,
            progressive_key: None,
            particles,
            flight_version: 0,
            particle_count: 0,
        }
    }

    fn prepare_wireframe(&mut self, device: &wgpu::Device) {
        if !self.wireframe || self.wire_pipelines.is_some() { return; }
        let cache = self.pipeline_cache.as_ref().map(|c| &c.pipeline);
        if !self.near_raster.pipeline_ready() {
            let compute = |entry| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry), layout: Some(&self.near_raster.pipeline_layout),
                module: &self.near_raster.module, entry_point: Some(entry),
                compilation_options: Default::default(), cache,
            });
            self.near_raster.set_pipelines(compute("release_near"), compute("mesh_near"));
        }
        self.wire_pipelines = Some(WireframePipelines {
            terrain: Self::make_world_mode_pipeline(device, &self.world_shader,
                &self.raster_pipeline_layout, "triangle wireframe terrain", "vs_raster", "fs_raster_wire",
                &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })], Some(wireframe_depth_state()), false, cache),
            scene: ScenePipelines {
                objects: make_object_pipeline(device, &self.object_shader, &self.scene_pipeline_layout,
                    "vs_object", "fs_object_wire", Some(wgpu::Face::Back), cache),
                inside: make_object_pipeline(device, &self.object_shader, &self.scene_pipeline_layout,
                    "vs_object_inside", "fs_object_wire", None, cache),
                particles: make_particle_pipeline(device, &self.particle_shader, &self.scene_pipeline_layout,
                    "fs_particle_wire", cache),
            },
        });
    }

    fn make_world_mode_pipeline(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        label: &'static str,
        vertex_entry: &'static str,
        fragment_entry: &'static str,
        targets: &[Option<wgpu::ColorTargetState>],
        depth_stencil: Option<wgpu::DepthStencilState>,
        smooth_enabled: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> wgpu::RenderPipeline {
        let constants = [
            ("ENABLE_SMOOTH_VOXELS", if smooth_enabled { 1.0 } else { 0.0 }),
            ("EVALUATE_SHADOWS", if fragment_entry == "fs_world_geometry" { 0.0 } else { 1.0 }),
        ];
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(vertex_entry),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
            },
            fragment: Some(wgpu::FragmentState {
                module: shader,
                entry_point: Some(fragment_entry),
                targets,
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache,
        })
    }

    fn history_targets(color_blend: Option<wgpu::BlendState>) -> [Option<wgpu::ColorTargetState>; 2] {
        [
            Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: color_blend,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: HISTORY_AUX_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
        ]
    }

    fn hdr_targets() -> [Option<wgpu::ColorTargetState>; 1] {
        [Some(wgpu::ColorTargetState {
            format: HDR_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })]
    }

    fn install_mode_pipelines(&mut self, pipelines: PreparedModePipelines) {
        if let Some(pipeline) = &pipelines.geometry_world { self.cached_traces[pipelines.smooth_enabled as usize].geometry = Some(pipeline.clone()); }
        if let Some(pipelines) = pipelines.geometry_scene { self.geometry_scene = Some(pipelines); }
        self.smoke_pipeline = pipelines.smoke.or(self.smoke_pipeline.take());
        self.light_trace_pipeline = pipelines.light_trace.or(self.light_trace_pipeline.take());
        self.light_history_pipeline = pipelines.light_history.or(self.light_history_pipeline.take());
        self.light_compose_pipeline = pipelines.light_compose.or(self.light_compose_pipeline.take());
        if let Some(pipelines) = pipelines.sample_scene { self.sample_scene = Some(pipelines); }
        if let Some((release, mesh)) = pipelines.near_compute { self.near_raster.set_pipelines(release, mesh); }
        if let Some(pipeline) = pipelines.smooth_update { self.smooth_volume.set_pipeline(pipeline); }
        let cache = &mut self.cached_traces[pipelines.smooth_enabled as usize];
        if let Some(pipeline) = &pipelines.samples { cache.samples = Some(pipeline.clone()); }
        if let Some(pipeline) = &pipelines.progressive { cache.progressive = Some(pipeline.clone()); }
        if let Some(pipeline) = &pipelines.direct { cache.direct = Some(pipeline.clone()); }
        if pipelines.progressive.is_some() {
            self.progressive_pipeline_smooth = Some(pipelines.smooth_enabled);
        }
        if pipelines.samples.is_some() {
            self.samples_pipeline_smooth = Some(pipelines.smooth_enabled);
        }
        // Replace the compiled variant. Keeping the old Some here made the
        // Smooth checkbox change state without changing the traced geometry.
        self.smooth_world_pipeline = pipelines.smooth_world.or(self.smooth_world_pipeline.take());
        self.smooth_fast_pipeline = pipelines.smooth_fast.or(self.smooth_fast_pipeline.take());
        self.full_world_pipeline = pipelines.full_world.or(self.full_world_pipeline.take());
        self.world_progressive_pipeline = pipelines.progressive.or(self.world_progressive_pipeline.take());
        self.world_direct_pipeline = pipelines.direct.or(self.world_direct_pipeline.take());
        self.world_samples_pipeline = pipelines.samples.or(self.world_samples_pipeline.take());
        self.world_samples_merge_pipeline = pipelines.samples_merge.or(self.world_samples_merge_pipeline.take());
        self.world_merge_pipeline = pipelines.merge.or(self.world_merge_pipeline.take());
        self.world_fill_pipeline = pipelines.fill.or(self.world_fill_pipeline.take());
        self.world_hybrid_pipeline = pipelines.hybrid.or(self.world_hybrid_pipeline.take());
        self.raster_pipeline = pipelines.raster.or(self.raster_pipeline.take());
        self.pending_mode_pipelines = None;
        log::info!("optional render pipelines ready");
    }

    /// Blocks only in offscreen captures and benchmarks, before measuring selected modes.
    pub fn wait_for_active_pipelines(&mut self, device: &wgpu::Device) {
        self.prepare_active_pipelines(device);
        if let Some(receiver) = self.pending_scene_pipelines.take() {
            self.full_scene_pipelines = Some(receiver.recv().expect("scene pipeline preparation failed"));
        }
        loop {
            self.poll_mode_pipelines();
            self.prepare_active_pipelines(device);
            let Some(receiver) = self.pending_mode_pipelines.take() else { return; };
            match receiver.recv() {
                Ok(pipelines) => self.install_mode_pipelines(pipelines),
                Err(error) => panic!("render pipeline preparation failed: {error}"),
            }
        }
    }

    fn poll_mode_pipelines(&mut self) {
        let result = match &self.pending_mode_pipelines {
            Some(receiver) => receiver.try_recv(),
            None => return,
        };
        match result {
            Ok(pipelines) => {
                self.install_mode_pipelines(pipelines);
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.pending_mode_pipelines = None;
                log::warn!("optional render pipeline compilation stopped unexpectedly");
            }
        }
    }

    /// Builds pipelines for selected optional modes off the render thread. The base world
    /// pipeline remains active until the selected mode is ready.
    pub fn prepare_active_pipelines(&mut self, device: &wgpu::Device) {
        // User-facing progressive modes now use the intersection cache. Keep legacy
        // pipeline code isolated for old captures, never prepare it for live rendering.
        let mode = self.progressive;
        self.progressive = 1;
        self.prepare_standard_pipelines(device);
        self.progressive = mode;
    }

    fn prepare_standard_pipelines(&mut self, device: &wgpu::Device) {
        if !self.world_visible || self.pending_mode_pipelines.is_some() {
            return;
        }
        let smooth_enabled = self.smooth_voxels;
        let smooth_update = smooth_enabled && !self.smooth_volume.pipeline_ready();
        let old_samples = self.progressive == PROGRESSIVE_SAMPLES && !self.samples_split_lighting;
        let smooth_fast = smooth_enabled && old_samples && self.smooth_fast_pipeline.is_none();
        let sample_scene = old_samples && self.sample_scene.is_none();
        let cached = &self.cached_traces[smooth_enabled as usize];
        let split = self.progressive == PROGRESSIVE_SAMPLES && self.samples_split_lighting;
        let split_world = split && cached.geometry.is_none();
        let split_lighting = split && (self.light_trace_pipeline.is_none()
            || self.light_history_pipeline.is_none() || self.light_compose_pipeline.is_none());
        let geometry_scene = split && self.geometry_scene.is_none();
        let smoke = self.dust && self.smoke_pipeline.is_none();
        if self.progressive == PROGRESSIVE_SAMPLES && cached.samples.is_some() {
            self.world_samples_pipeline = cached.samples.clone();
            self.samples_pipeline_smooth = Some(smooth_enabled);
        }
        if self.progressive > 1 && cached.progressive.is_some() && cached.direct.is_some() {
            self.world_progressive_pipeline = cached.progressive.clone();
            self.world_direct_pipeline = cached.direct.clone();
            self.progressive_pipeline_smooth = Some(smooth_enabled);
        }
        let full_world = self.progressive == 1 && !smooth_enabled && self.full_world_pipeline.is_none();
        let samples = self.progressive == PROGRESSIVE_SAMPLES && !split
            && (self.world_samples_pipeline.is_none()
                || self.world_samples_merge_pipeline.is_none()
                || self.world_fill_pipeline.is_none()
                || self.samples_pipeline_smooth != Some(smooth_enabled));
        let progressive = self.progressive > 1
            && (self.world_progressive_pipeline.is_none()
                || self.world_direct_pipeline.is_none()
                || self.world_merge_pipeline.is_none()
                || self.world_fill_pipeline.is_none()
                || self.progressive_pipeline_smooth != Some(smooth_enabled));
        let raster = self.raster_near > 0.0
            && self.progressive == 1
            && !smooth_enabled
            && (self.raster_pipeline.is_none()
                || self.world_hybrid_pipeline.is_none()
                || !self.near_raster.pipeline_ready());
        let smooth_world = smooth_enabled && self.progressive == 1 && self.smooth_world_pipeline.is_none();
        if !samples && !progressive && !raster && !smooth_world && !full_world && !smooth_update && !sample_scene && !smooth_fast
            && !split_world && !split_lighting && !geometry_scene && !smoke {
            return;
        }

        let device = device.clone();
        let pipeline_cache = self.pipeline_cache.clone();
        let base_shader = self.world_shader.clone();
        let lighting_layouts = self.lighting_layouts.clone();
        let smooth_shader_source = self.smooth_shader_source.clone();
        let smooth_update_module = self.smooth_volume.module.clone();
        let smooth_update_layout = self.smooth_volume.pipeline_layout.clone();
        let scene_layout = self.scene_pipeline_layout.clone();
        let fill_layout = self.fill_pipeline_layout.clone();
        let hybrid_layout = self.hybrid_pipeline_layout.clone();
        let raster_layout = self.raster_pipeline_layout.clone();
        let mesh_module = self.near_raster.module.clone();
        let mesh_layout = self.near_raster.pipeline_layout.clone();
        let object_shader = self.object_shader.clone();
        let particle_shader = self.particle_shader.clone();
        let smoke_layout = self.smoke_pipeline_layout.clone();
        let (sender, receiver) = std::sync::mpsc::channel();
        self.pending_mode_pipelines = Some(receiver);
        let spawned = crate::spawn_pipeline("optional-render-pipelines", move || {
                let cache_ref = pipeline_cache.as_ref().map(|cache| &cache.pipeline);
                let shader = if smooth_enabled {
                    create_world_shader_module(
                        &device,
                        "smooth world pass",
                        include_str!("shaders/common.wgsl"),
                        &smooth_shader_source,
                    )
                } else {
                    base_shader.clone()
                };
                let mut pipelines = PreparedModePipelines {
                    smooth_enabled,
                    ..Default::default()
                };
                if smooth_update {
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "smooth occupancy update");
                    pipelines.smooth_update = Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("smooth voxel occupancy"), layout: Some(&smooth_update_layout),
                        module: &smooth_update_module, entry_point: Some("update_smooth_volume"),
                        compilation_options: Default::default(), cache: cache_ref,
                    }));
                }
                if full_world {
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "full world");
                    pipelines.full_world = Some(Self::make_world_mode_pipeline(
                        &device, &base_shader, &scene_layout, "full world pass",
                        "vs_fullscreen", "fs_world", &Self::hdr_targets(),
                        Some(depth_state(wgpu::CompareFunction::Always)), false,
                        cache_ref,
                    ));
                }
                if smooth_world {
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "smooth world");
                    let targets = Self::hdr_targets();
                    pipelines.smooth_world = Some(Self::make_world_mode_pipeline(
                        &device,
                        &shader,
                        &scene_layout,
                        "smooth world pass",
                        "vs_fullscreen",
                        "fs_world",
                        &targets,
                        Some(depth_state(wgpu::CompareFunction::Always)),
                        true,
                        cache_ref,
                    ));
                }
                if smooth_fast {
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "smooth fast seed");
                    pipelines.smooth_fast = Some(Self::make_world_mode_pipeline(
                        &device, &shader, &scene_layout, "full-resolution smooth seed",
                        "vs_fullscreen", "fs_world_fast", &Self::hdr_targets(),
                        Some(depth_state(wgpu::CompareFunction::Always)), true, cache_ref,
                    ));
                }
                if samples {
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "Samples world");
                    let blend = wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Constant,
                            dst_factor: wgpu::BlendFactor::OneMinusConstant,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Constant,
                            dst_factor: wgpu::BlendFactor::OneMinusConstant,
                            operation: wgpu::BlendOperation::Add,
                        },
                    };
                    let targets = Self::history_targets(None);
                    pipelines.samples = Some(Self::make_world_mode_pipeline(
                        &device,
                        &shader,
                        &scene_layout,
                        "sample accumulation world trace",
                        "vs_fullscreen",
                        "fs_world_samples",
                        &targets,
                        Some(depth_state(wgpu::CompareFunction::Always)),
                        smooth_enabled,
                        cache_ref,
                    ));
                    let targets = Self::history_targets(Some(blend));
                    pipelines.samples_merge = Some(Self::make_world_mode_pipeline(
                        &device,
                        &base_shader,
                        &fill_layout,
                        "sample accumulation merge",
                        "vs_fullscreen",
                        "fs_world_samples_merge",
                        &targets,
                        None,
                        false,
                        cache_ref,
                    ));
                    let targets = Self::hdr_targets();
                    pipelines.fill = Some(Self::make_world_mode_pipeline(
                        &device,
                        &shader,
                        &fill_layout,
                        "progressive world fill",
                        "vs_fullscreen",
                        "fs_world_fill",
                        &targets,
                        Some(depth_state(wgpu::CompareFunction::Always)),
                        smooth_enabled,
                        cache_ref,
                    ));
                }
                if sample_scene {
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "Samples buildings and flights");
                    pipelines.sample_scene = Some(ScenePipelines {
                        inside: make_object_pipeline(&device, &object_shader, &scene_layout,
                            "vs_object_inside_samples", "fs_object_samples", None, cache_ref),
                        objects: make_object_pipeline(&device, &object_shader, &scene_layout,
                            "vs_object_samples", "fs_object_samples", Some(wgpu::Face::Back), cache_ref),
                        particles: make_particle_pipeline(&device, &particle_shader, &scene_layout, "fs_particle_samples", cache_ref),
                    });
                }
                if smoke {
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "smoke");
                    // Premultiplied colour over the scene; the HDR alpha channel is kept.
                    let blend = wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    };
                    pipelines.smoke = Some(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("smoke"), layout: Some(&smoke_layout),
                        vertex: wgpu::VertexState { module: &particle_shader, entry_point: Some("vs_smoke"), buffers: &[],
                            compilation_options: Default::default() },
                        fragment: Some(wgpu::FragmentState { module: &particle_shader, entry_point: Some("fs_smoke"),
                            targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
                            compilation_options: Default::default() }),
                        primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Front), ..Default::default() },
                        depth_stencil: None, multisample: Default::default(), multiview: None, cache: cache_ref,
                    }));
                }
                if split_world {
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "Samples surface buffers");
                    pipelines.geometry_world = Some(Self::make_world_mode_pipeline(
                        &device, &shader, &scene_layout, "samples surface buffers",
                        "vs_fullscreen", "fs_world_geometry", &sample_lighting::geometry_targets(),
                        Some(depth_state(wgpu::CompareFunction::Always)), smooth_enabled, cache_ref,
                    ));
                }
                if geometry_scene {
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "Samples surface buildings and flights");
                    pipelines.geometry_scene = Some(ScenePipelines {
                        inside: make_object_pipeline(&device, &object_shader, &scene_layout,
                            "vs_object_inside", "fs_object_geometry", None, cache_ref),
                        objects: make_object_pipeline(&device, &object_shader, &scene_layout,
                            "vs_object", "fs_object_geometry", Some(wgpu::Face::Back), cache_ref),
                        particles: make_particle_pipeline(&device, &particle_shader, &scene_layout, "fs_particle_geometry", cache_ref),
                    });
                }
                if split_lighting {
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "Samples lighting");
                    // Smooth shadows are selected by the frame flag, so one module serves both.
                    let module = create_world_shader_module(&device, "samples lighting",
                        include_str!("shaders/common.wgsl"), include_str!("shaders/sample_lighting.wgsl"));
                    let light = |label, layout, entry, format, depth| Self::make_world_mode_pipeline(
                        &device, &module, layout, label, "vs_fullscreen", entry,
                        &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                        depth, false, cache_ref,
                    );
                    pipelines.light_trace = Some(light("samples sun visibility trace", &lighting_layouts.trace_pipeline,
                        "fs_light_trace", HDR_FORMAT, None));
                    pipelines.light_history = Some(light("samples lighting history", &lighting_layouts.history_pipeline,
                        "fs_light_history", sample_lighting::LIGHT_FORMAT, None));
                    pipelines.light_compose = Some(light("samples lighting compose", &lighting_layouts.compose_pipeline,
                        "fs_light_compose", HDR_FORMAT, Some(depth_state(wgpu::CompareFunction::Always))));
                }
                if progressive {
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "progressive 2x2/4x4");
                    let targets = Self::history_targets(None);
                    pipelines.progressive = Some(Self::make_world_mode_pipeline(
                        &device,
                        &shader,
                        &scene_layout,
                        "progressive world trace",
                        "vs_progressive",
                        "fs_world_progressive",
                        &targets,
                        None,
                        smooth_enabled,
                        cache_ref,
                    ));
                    // Edited tiles reuse the trace pipeline (instance 1): a second copy of
                    // the shading code cost as much cold compile time as the first.
                    pipelines.direct = pipelines.progressive.clone();
                    pipelines.merge = Some(Self::make_world_mode_pipeline(
                        &device,
                        &shader,
                        &fill_layout,
                        "progressive world merge",
                        "vs_fullscreen",
                        "fs_world_merge",
                        &targets,
                        None,
                        smooth_enabled,
                        cache_ref,
                    ));
                    let targets = Self::hdr_targets();
                    pipelines.fill = Some(Self::make_world_mode_pipeline(
                        &device,
                        &shader,
                        &fill_layout,
                        "progressive world fill",
                        "vs_fullscreen",
                        "fs_world_fill",
                        &targets,
                        Some(depth_state(wgpu::CompareFunction::Always)),
                        smooth_enabled,
                        cache_ref,
                    ));
                }
                if raster {
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "near raster");
                    let compute = |entry| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(entry), layout: Some(&mesh_layout), module: &mesh_module,
                        entry_point: Some(entry), compilation_options: Default::default(), cache: cache_ref,
                    });
                    pipelines.near_compute = Some((compute("release_near"), compute("mesh_near")));
                    let targets = [Some(wgpu::ColorTargetState {
                        format: RASTER_ID_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })];
                    pipelines.raster = Some(Self::make_world_mode_pipeline(
                        &device,
                        &shader,
                        &raster_layout,
                        "near raster pass",
                        "vs_raster",
                        "fs_raster",
                        &targets,
                        Some(depth_state(wgpu::CompareFunction::Greater)),
                        smooth_enabled,
                        cache_ref,
                    ));
                    let targets = Self::hdr_targets();
                    pipelines.hybrid = Some(Self::make_world_mode_pipeline(
                        &device,
                        &shader,
                        &hybrid_layout,
                        "hybrid world pass",
                        "vs_fullscreen",
                        "fs_world_hybrid",
                        &targets,
                        Some(depth_state(wgpu::CompareFunction::Always)),
                        smooth_enabled,
                        cache_ref,
                    ));
                }
                let _ = sender.send(pipelines);
            });
        if let Err(error) = spawned {
            self.pending_mode_pipelines = None;
            log::warn!("could not start optional render pipeline compilation: {error}");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniforms: &wgpu::Buffer,
        gpu_world: &GpuWorld,
        materials: &wgpu::Buffer,
        flags: &wgpu::Buffer,
        feedback: &wgpu::Buffer,
        height_view: &wgpu::TextureView,
        particles: Option<&wgpu::Buffer>,
        clipmaps: Option<(&Clipmaps, &SmoothVolume)>,
    ) -> wgpu::BindGroup {
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: gpu_world.grid_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: gpu_world.table_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: gpu_world.brick_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: materials.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: flags.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: gpu_world.brick_lod_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: feedback.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(height_view),
            },
        ];
        if let Some((cache, smooth)) = clipmaps {
            entries.push(wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(&cache.view),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::Sampler(&cache.sampler),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&smooth.view),
            });
        }
        if let Some(flights) = particles {
            entries.push(wgpu::BindGroupEntry {
                binding: 11,
                resource: flights.as_entire_binding(),
            });
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel bind group"),
            layout,
            entries: &entries,
        })
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let sized_texture = |label, format, usage, size: (u32, u32)| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size.0.max(1),
                        height: size.1.max(1),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let texture = |label, format, usage| sized_texture(label, format, usage, size);
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let hdr = texture("hdr", HDR_FORMAT, usage);
        let depth = texture("depth", DEPTH_FORMAT, usage);
        let depth_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest depth"),
            ..Default::default()
        });
        let composite_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite inputs"),
            layout: &self.composite_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&depth_sampler),
                },
            ],
        });
        let history_color = texture("progressive history colour", HDR_FORMAT, usage);
        let history_aux = texture("progressive history depth", HISTORY_AUX_FORMAT, usage);
        let compact = (size.0.div_ceil(SAMPLE_TILE) * SAMPLE_TILE, size.1.div_ceil(SAMPLE_TILE) * SAMPLE_TILE);
        let sample_color = sized_texture("progressive samples colour", HDR_FORMAT, usage, compact);
        let sample_aux = sized_texture("progressive samples depth", HISTORY_AUX_FORMAT, usage, compact);
        let sample_depth = sized_texture("sample geometry depth", DEPTH_FORMAT, usage, compact);
        let pair_group = |label, color: &wgpu::TextureView, aux: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.fill_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(color),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(aux),
                    },
                ],
            })
        };
        let fill_group = pair_group("progressive history", &history_color, &history_aux);
        let merge_group = pair_group("progressive samples", &sample_color, &sample_aux);
        let raster_ids = texture("near raster face ids", RASTER_ID_FORMAT, usage);
        let hybrid_group = self.near_raster.hybrid_group(device, &raster_ids);
        let smoke_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smoke scene depth"),
            layout: &self.smoke_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&depth) },
                wgpu::BindGroupEntry { binding: 1, resource: self.dust_buffer.as_entire_binding() },
            ],
        });
        self.targets = Some(Targets {
            size,
            hdr,
            depth,
            composite_group,
            history_color,
            history_aux,
            fill_group,
            sample_color,
            sample_aux,
            sample_depth,
            merge_group,
            raster_ids,
            hybrid_group,
            smoke_group,
        });
        // Fresh history textures hold no valid samples; the lighting buffers bind the old atlas.
        self.progressive_key = None;
        self.sample_lighting = None;
    }

    /// Advances the progressive phase, or starts a new view stamp when anything the history
    /// depends on changed. Returns the block edge (1 = off or samples), phase and stamp. The
    /// phase is the frame within a block cycle, or the sample index when accumulating.
    fn progressive_state(
        &mut self,
        progressive: u32,
        camera: &Camera,
        internal: (u32, u32),
        debug_flags: u32,
        lighting: Vec4,
    ) -> (u32, u32, u32) {
        let accumulate = progressive == PROGRESSIVE_SAMPLES;
        let block = match progressive {
            2 | 4 => progressive,
            PROGRESSIVE_SAMPLES => SAMPLE_TILE,
            _ => 1,
        };
        if block == 1 && !accumulate {
            self.progressive_key = None;
            return (1, 0, 0);
        }
        let key = ProgressiveView {
            camera: *camera,
            internal,
            block,
            debug_flags,
            shadows: self.shadows,
            lighting: if accumulate { lighting } else { Vec4::ZERO },
            world_revision: if accumulate { self.world_revision } else { 0 },
        };
        if self.progressive_key.is_some_and(|previous| previous.matches(&key)) {
            self.progressive_phase = if accumulate {
                let sweep = internal.0.div_ceil(SAMPLE_TILE) * internal.1.div_ceil(SAMPLE_TILE) * SAMPLE_TILE * SAMPLE_TILE;
                if self.sample_cursor >= sweep {
                    self.sample_cursor = 0;
                    self.progressive_phase.saturating_add(1)
                } else {
                    self.progressive_phase
                }
            } else {
                (self.progressive_phase + 1) % (block * block)
            };
        } else {
            self.progressive_key = Some(key);
            self.progressive_phase = 0;
            self.sample_cursor = 0;
            // Stamp 0 never matches, so cleared history reads as stale.
            self.progressive_stamp = self.progressive_stamp % (STAMP_WRAP - 1) + 1;
        }
        (block, self.progressive_phase, self.progressive_stamp)
    }

    /// Uploads world changes made since the last call.
    pub fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &mut World) {
        if self.feedback_pending {
            let (tx, rx) = std::sync::mpsc::channel();
            self.feedback_readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
            self.feedback_map = Some(rx);
            self.feedback_pending = false;
        }
        let _ = device.poll(wgpu::PollType::Poll);
        let mut visible = Vec::new();
        if let Some(result) = self.feedback_map.as_ref().and_then(|rx| rx.try_recv().ok()) {
            if result.is_ok() {
                let data = self.feedback_readback.slice(..).get_mapped_range();
                visible = bytemuck::cast_slice::<u8, u32>(&data)
                    .iter()
                    .filter_map(|&v| v.checked_sub(1))
                    .collect();
                drop(data);
                self.feedback_readback.unmap();
            }
            self.feedback_map = None;
        }
        world.stream_visible(&visible, self.focus);
        // Before the voxel upload: the grid and the cubes must describe one tick.
        self.sync_flights(queue, world);
        self.gpu_world.sync(device, queue, world);
        if self.gpu_world.generation != self.bound_generation {
            self.bind_group = Self::make_bind_group(
                device,
                &self.layout,
                &self.uniforms,
                &self.gpu_world,
                &self.materials,
                &self.flags,
                &self.feedback,
                &self.height_view,
                Some(&self.particles),
                Some((&self.clipmaps, &self.smooth_volume)),
            );
            self.source_group = Self::make_bind_group(
                device,
                &self.source_layout,
                &self.uniforms,
                &self.gpu_world,
                &self.materials,
                &self.flags,
                &self.feedback,
                &self.height_view,
                None,
                None,
            );
            self.bound_generation = self.gpu_world.generation;
        }
    }

    /// Uploads the in-flight voxels and hides their destination cells in the GPU copy of the
    /// grid. Runs before the voxel upload so the grid and the particles describe one tick.
    fn sync_flights(&mut self, queue: &wgpu::Queue, world: &World) {
        if world.flights_version() == self.flight_version {
            return;
        }
        self.flight_version = world.flights_version();
        let flights: Vec<_> = world.flights().iter()
            .filter(|f| f.tag != vi_world::FLIGHT_TAG_TRANSPORT_PROXY)
            .take(MAX_PARTICLES).copied().collect();

        let instances: Vec<GpuFlight> = flights
            .iter()
            .map(|f| GpuFlight {
                from: f.from.to_array(),
                material: f.material as u32,
                to: f.to.to_array(),
                age: f.age as f32,
                _pad: [0.0; 3],
                duration: f.duration.max(1) as f32,
            })
            .collect();
        if !instances.is_empty() {
            queue.write_buffer(&self.particles, 0, bytemuck::cast_slice(&instances));
        }
        self.particle_count = instances.len() as u32;

        // Moves beyond the drawn flights are not animated and stay visible in the grid.
        self.gpu_world.set_hidden(
            flights.iter().filter(|f| f.hides_destination).map(|f| f.destination())
                .chain(world.flights().iter().filter(|f| f.tag == vi_world::FLIGHT_TAG_TRANSPORT_PROXY).map(|f| f.destination())),
        );
        if self.dust {
            emit_dust(&mut self.dust_puffs, &flights, world.materials(), -1.0);
        }
    }

    /// Replaces the boxes drawn by the object pass.
    pub fn set_objects(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        objects: &[ObjectInstance],
    ) {
        if bytemuck::cast_slice::<_, u8>(&self.objects) != bytemuck::cast_slice::<_, u8>(objects) {
            self.objects.clear();
            self.objects.extend_from_slice(objects);
            self.objects_dirty = true;
        }
    }

    /// Uploads glTF instances, reusing meshes/textures when only the animation pose changes.
    pub fn set_models(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, instances: &[crate::ModelInstance]) -> anyhow::Result<()> {
        if self.models.is_none() && !instances.is_empty() {
            self.models = Some(crate::model_gpu::ModelRenderer::new(device, &self.layout));
        }
        if let Some(models) = &mut self.models {
            models.set_settings(queue, self.model_pbr);
            models.set_instances(device, queue, instances)?;
        }
        Ok(())
    }

    /// Supplies receiver curves and binned grain trajectories; the shared ribbon topology
    /// stays on the GPU. Call with an empty list when suction stops.
    pub fn set_vortices(&mut self, inputs: Vec<crate::VacuumVortex>, settings: crate::VortexSettings) {
        self.vortex_inputs = inputs;
        self.vortex_settings = settings.validated();
    }

    /// Shows or hides the terrain and world objects while keeping the sky pass active.
    pub fn set_world_visible(&mut self, visible: bool) {
        if self.world_visible != visible {
            self.world_visible = visible;
            self.progressive_key = None;
        }
    }

    fn prepare_objects(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        position: Vec3,
        view_proj: Mat4,
    ) {
        let mut key = [0.0; 19];
        key[..16].copy_from_slice(&view_proj.to_cols_array());
        key[16..].copy_from_slice(&position.to_array());
        if !self.objects_dirty && self.object_view == Some(key) {
            return;
        }
        let ordinary: Vec<_> = self.objects.iter().copied().filter(|o| o.block >= 0.0).collect();
        let markers: Vec<_> = self.objects.iter().copied().filter(|o| o.block < 0.0).collect();
        let (mut visible, outside) = visible_objects(&ordinary, position, view_proj);
        self.instance_count = visible.len() as u32;
        let (marker_visible, _) = visible_objects(&markers, position, view_proj);
        self.marker_count = marker_visible.len() as u32;
        visible.extend(marker_visible);
        let needed = std::mem::size_of_val(visible.as_slice()) as u64;
        if needed > self.instances.size() {
            self.instances = create_instance_buffer(device, visible.len().next_power_of_two());
        }
        if !visible.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&visible));
        }
        self.outside_count = outside;
        self.object_view = Some(key);
        self.objects_dirty = false;
    }

    pub fn cache_stats(&self) -> crate::CacheStats { self.cached_renderer.as_ref().map_or(crate::CacheStats::default(),|c|c.stats) }

    pub fn upload_stats(&self) -> UploadStats {
        let mut stats = self.gpu_world.stats;
        stats.gpu_bytes += (self.terrain[2] as u64).pow(2) * 6 * 4
            + self.feedback.size()
            + self.feedback_readback.size()
            + self.flags.size()
            + self.clipmaps.bytes()
            + self.smooth_volume.bytes();
        stats
    }

    /// Chunks tinted when `show_flagged_chunks` is on (e.g. active simulation chunks).
    pub fn set_flagged_chunks(&mut self, queue: &wgpu::Queue, chunks: impl Iterator<Item = u32>) {
        self.flag_words.fill(0);
        let mut chunks: Vec<_> = chunks.take(FEEDBACK_WORDS - 1).collect();
        chunks.sort_unstable();
        chunks.dedup();
        self.flag_words[0] = chunks.len() as u32;
        self.flag_words[1..chunks.len() + 1].copy_from_slice(&chunks);
        queue.write_buffer(&self.flags, 0, bytemuck::cast_slice(&self.flag_words));
    }

    /// Records the three passes, finishing in `view`.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        size: (u32, u32),
        camera: &Camera,
        scene: &SceneParams,
    ) {
        self.focus = camera.position;
        for puff in &mut self.dust_puffs {
            if puff.born < 0.0 { puff.born = scene.time; }
        }
        self.dust_puffs.retain(|puff| self.dust && scene.time >= puff.born && scene.time - puff.born < DUST_LIFETIME);
        if !self.dust_puffs.is_empty() {
            queue.write_buffer(&self.dust_buffer, 0, bytemuck::cast_slice(&self.dust_puffs));
        }
        self.feedback_frame = self.feedback_frame.wrapping_add(1);
        self.poll_mode_pipelines();
        if let Some(Ok(pipelines)) = self.pending_scene_pipelines.as_ref().map(|rx| rx.try_recv()) {
            self.full_scene_pipelines = Some(pipelines);
            self.pending_scene_pipelines = None;
            log::info!("scene shadow pipelines ready");
        }
        self.prepare_wireframe(device);
        self.prepare_active_pipelines(device);
        if let Some(timer) = &self.timer {
            self.sample_budget.poll(device, timer.period);
        }
        let scale = self.render_scale.clamp(MIN_RENDER_SCALE, 1.0);
        let scaled = |v: u32| ((v as f32 * scale).round() as u32).max(1);
        let internal = (scaled(size.0), scaled(size.1));
        self.ensure_targets(device, internal);
        if self.progressive == PROGRESSIVE_SAMPLES && self.samples_split_lighting
            && self.sample_lighting.as_ref().is_none_or(|lighting| lighting.size != internal)
        {
            let raw_light = &self.targets.as_ref().expect("targets created above").sample_color;
            self.sample_lighting = Some(SampleLighting::new(device, internal, &self.lighting_layouts, raw_light));
        }
        let forward = camera.forward.normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let aspect = size.0 as f32 / size.1.max(1) as f32;
        let tan_half = (camera.fov_y * 0.5).tan();
        let pixel_angle = 2.0 * tan_half / internal.1 as f32;
        let earth_dir = scene.earth_dir.normalize();
        let earth_axis = if earth_dir.y.abs() > 0.9 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let earth_x = earth_dir.cross(earth_axis).normalize();
        let earth_y = earth_x.cross(earth_dir);
        // Camera-relative so object vertices keep precision far from the world origin.
        let view_matrix = Mat4::look_to_rh(Vec3::ZERO, forward, up);
        let proj = Mat4::perspective_infinite_reverse_rh(camera.fov_y, aspect, NEAR);
        let view_proj = proj * view_matrix;
        self.prepare_objects(device, queue, camera.position, view_proj);
        let (preview_center, preview_axes) = match scene.preview {
            Some(b) => {
                let flag = 1.0 + 2.0 * b.kind as u32 as f32 + if b.valid { 0.0 } else { 1.0 };
                let axis = |v: Vec3, h: f32| (b.rotation * v).extend(h).to_array();
                (
                    b.center.extend(flag).to_array(),
                    [
                        axis(Vec3::X, b.half_extents.x),
                        axis(Vec3::Y, b.half_extents.y),
                        axis(Vec3::Z, b.half_extents.z),
                    ],
                )
            }
            None => ([0.0; 4], [[0.0; 4]; 3]),
        };
        let wants_cache = (self.progressive != 1 || self.gi) && !self.wireframe && !self.ray_cost && self.world_visible;
        if wants_cache && crate::cached::CachedRenderer::supported(device, internal) {
            if self.cached_renderer.as_ref().is_none_or(|c| c.size()!=internal) {
                self.cached_renderer=Some(crate::cached::CachedRenderer::new(device,internal,&self.layout,&self.near_raster.hybrid_layout,self.pipeline_cache.clone()));
            }
            if let Some(c)=&mut self.cached_renderer {c.poll(device,queue.get_timestamp_period());}
        } else { self.cached_renderer=None; }
        let cache_active=wants_cache && self.cached_renderer.as_ref().is_some_and(|c|c.ready())
            && (!self.smooth_voxels || self.smooth_volume.pipeline_ready());
        let progressive = 1;
        let split = progressive == PROGRESSIVE_SAMPLES && self.samples_split_lighting;
        let smooth_active = !self.wireframe && self.smooth_voxels && (cache_active || match progressive {
            // Readiness above already required the matching surface variant.
            PROGRESSIVE_SAMPLES if split => true,
            PROGRESSIVE_SAMPLES => self.samples_pipeline_smooth == Some(true),
            2 | 4 => self.progressive_pipeline_smooth == Some(true),
            _ => self.smooth_world_pipeline.is_some(),
        });
        let accumulate = progressive == PROGRESSIVE_SAMPLES && !split;
        if (accumulate || split) && !self.ray_cost && (self.sample_object_reference.len() != self.objects.len()
            || self.sample_object_reference.iter().zip(&self.objects).any(|(a, b)| {
                a.material != b.material || a.block != b.block
                    || !Vec3::from(a.center).abs_diff_eq(Vec3::from(b.center), VIEW_POSITION_EPS)
                    || !Vec3::from(a.half_extents).abs_diff_eq(Vec3::from(b.half_extents), 1e-3)
                    || !Vec4::from(a.rotation).abs_diff_eq(Vec4::from(b.rotation), 1e-4)
            }))
        {
            // Compare against the last invalidated pose: small rounding errors remain
            // harmless, while slow real movement eventually invalidates the history.
            self.sample_object_reference.clone_from(&self.objects);
            self.world_revision = self.world_revision.wrapping_add(1);
        }
        let debug_flags = scene.show_flagged_chunks as u32
            | (self.ray_cost as u32) << 1
            | if self.wireframe { WIREFRAME_FLAG } else { 0 }
            | if accumulate { ACCUMULATE_FLAG } else { 0 }
            | if smooth_active { SMOOTH_FLAG } else { 0 };
        if !self.gpu_world.changed_regions.is_empty()
            || !self.gpu_world.edited_chunks.is_empty()
            || self.seen_flight_version != self.flight_version
        {
            self.world_revision = self.world_revision.wrapping_add(1);
        }
        self.seen_flight_version = self.flight_version;
        let lighting = scene.sun_dir.normalize().extend(scene.sun_intensity + if scene.flashlight { 100.0 } else { 0.0 });
        let light_frame = if split {
            Some(self.sample_lighting.as_mut().expect("lighting buffers prepared").begin(
                *camera, view_proj, self.world_revision, lighting, self.shadows, self.smooth_voxels,
            ))
        } else { None };
        let (block, phase, stamp) = self.progressive_state(if split { 1 } else { progressive }, camera, internal, debug_flags, lighting);
        let tiles_x = internal.0.div_ceil(SAMPLE_TILE);
        let tiles = tiles_x * internal.1.div_ceil(SAMPLE_TILE);
        let sweep = tiles * SAMPLE_TILE * SAMPLE_TILE;
        let sample_count = if accumulate {
            self.sample_budget.count(tiles, sweep).min(sweep - self.sample_cursor)
        } else if split {
            // Full coverage prevents a visible lattice when the simulation keeps changing.
            internal.0 * internal.1
        } else { 0 };
        let seed_samples = accumulate && phase == 0 && self.sample_cursor == 0;
        self.last_samples_seeded = seed_samples;
        let edits = std::mem::take(&mut self.gpu_world.edited_chunks);
        let edit_rects = if block > 1 {
            edit_rects(&edits, self.gpu_world.dims(), camera.position, view_proj, internal)
        } else {
            Vec::new()
        };
        let changed = std::mem::take(&mut self.gpu_world.changed_regions);
        if cache_active {
            let mut invalidations=edits.clone();
            invalidations.extend(changed.iter().map(|&r|(r,u64::MAX)));
            let rects=self::edit_rects(&invalidations,self.gpu_world.dims(),camera.position,view_proj,internal);
            self.cached_renderer.as_mut().unwrap().prepare(device,queue,*camera,self.smooth_voxels,
                self.progressive!=1,self.gi,&rects,self.world_revision,lighting.to_array(),self.timer.is_some());
        }

        // Build only the usable near radius: hits stop where a pixel spans a voxel,
        // as traced rays do. Region/travel margins are clipped in the raster shader.
        let raster_ready = self.raster_pipeline.is_some() && self.world_hybrid_pipeline.is_some() && self.near_raster.pipeline_ready();
        let raster = if self.wireframe {
            let terrain = (self.terrain[0], self.terrain[1]);
            self.world_visible && self.near_raster.prepare(queue, &self.gpu_world, camera.position,
                self.raster_near.max(128.0), &changed, self.center, terrain)
        } else { self.raster_near > 0.0
            && block == 1
            && !accumulate
            && !split
            && !self.smooth_voxels
            && self.world_visible
            && raster_ready
            && {
            let terrain = (self.terrain[0], self.terrain[1]);
            self.near_raster.prepare(queue, &self.gpu_world, camera.position, self.raster_near.min(pixel_angle.recip()), &changed, self.center, terrain)
        }};
        if !raster {
            self.near_raster.invalidate();
        }
        let raster_radius = if raster { self.raster_near.min(pixel_angle.recip()) } else { 0.0 };
        self.clipmaps.prepare(queue, camera.position, &changed, self.gpu_world.dims());
        let smooth_active = smooth_active && self.world_visible;
        self.smooth_volume.prepare(queue, camera.position, &changed, self.gpu_world.dims(), smooth_active);
        let uniforms = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            cam_pos: camera.position.extend(pixel_angle).to_array(),
            cam_right: (right * (tan_half * aspect)).extend(0.0).to_array(),
            cam_up: (up * tan_half).extend(0.0).to_array(),
            cam_fwd: forward.extend(if scene.flashlight { 1.0 } else { 0.0 }).to_array(),
            sun_dir: scene
                .sun_dir
                .normalize()
                .extend(scene.sun_intensity)
                .to_array(),
            earth_dir: earth_dir
                .extend(scene.earth_radius.sin().recip())
                .to_array(),
            earth_x: earth_x.extend((scene.earth_rotation + 0.6435011).cos()).to_array(),
            earth_y: earth_y.extend((scene.earth_rotation + 0.6435011).sin()).to_array(),
            world: self.center.extend(self.radius).to_array(),
            resolution: [
                2.0 / internal.0 as f32,
                2.0 / internal.1 as f32,
                scene.time,
                scene.sun_visibility.clamp(0.0, 1.0),
            ],
            highlight: match scene.highlight {
                Some(c) => [c.x, c.y, c.z, 1],
                None => [0; 4],
            },
            preview_center,
            preview_x: preview_axes[0],
            preview_y: preview_axes[1],
            preview_z: preview_axes[2],
            preview_parts: scene.preview.map_or([[0.0; 4]; 64], |b| b.parts),
            params: [
                NEAR,
                internal.0 as f32 / size.0.max(1) as f32,
                internal.1 as f32 / size.1.max(1) as f32,
                self.shadows.shader_value(),
            ],
            lod_distances: [raster_radius, 0.0, 0.0, 2.0 * self.radius],
            terrain: self.terrain,
            dims: [
                self.gpu_world.dims(),
                debug_flags,
                self.feedback_frame,
                self.gpu_world.dims().div_ceil(8),
            ],
            anim: [scene.tick_alpha.clamp(0.0, 1.0), block as f32,
                light_frame.as_ref().map_or(if accumulate { phase % SAMPLE_WRAP } else { phase }, |f| f.sample_index) as f32, stamp as f32],
            samples: [if split { 0 } else { self.sample_cursor }, sample_count, tiles_x, tiles],
            clip_levels: self.clipmaps.levels,
            previous_view_proj: light_frame.as_ref().map_or([[0.0; 4]; 4], |f| f.previous_view_proj),
            previous_cam_pos: light_frame.as_ref().map_or([0.0; 4], |f| f.previous_camera),
            history_state: light_frame.as_ref().map_or([0; 4], |f| f.state),
            fog: [
                self.fog_distance_m.max(0.0) * vi_core::units::VOXELS_PER_METRE,
                self.fog_density.max(0.0) * vi_core::units::WORLD_VOXEL_SIZE_M,
                self.terrain[1] + (self.radius * 0.03).clamp(24.0, 128.0),
                (self.radius * 0.03).clamp(24.0, 128.0),
            ],
            fog_color: [self.fog_color[0], self.fog_color[1], self.fog_color[2], 0.0],
            helmet: [scene.helmet_visible as u8 as f32, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        self.clipmaps.encode(
            encoder,
            &self.source_group,
            self.timer
                .as_ref()
                .map(|timer| timer.compute_writes(3)),
        );
        self.smooth_volume.encode(encoder, &self.source_group, self.timer.as_ref().map(|timer| timer.compute_writes(8)));
        if raster {
            self.near_raster.encode(
                encoder,
                &self.source_group,
                self.timer.as_ref().map(|timer| timer.compute_writes(5)),
            );
        }
        if self.vortices.is_none() && !self.vortex_inputs.is_empty() {
            self.vortices = Some(crate::vortex::VortexRenderer::new(device));
        }
        if let Some(vortices) = &mut self.vortices {
            vortices.prepare(device, queue, &self.vortex_inputs, self.vortex_settings, camera,
                view_proj, scene.time, NEAR, internal, &self.targets.as_ref().unwrap().depth);
        }
        let targets = self.targets.as_ref().expect("targets created above");

        let timer = self.timer.as_ref();
        if self.wireframe {
            let pipelines = self.wire_pipelines.as_ref().expect("wireframe prepared");
            let mut pass = scene_pass(encoder, targets, None, "triangle wireframe", true, 0);
            pass.set_bind_group(0, &self.bind_group, &[]);
            if raster {
                pass.set_pipeline(&pipelines.terrain);
                pass.set_bind_group(1, &self.near_raster.geometry_group, &[]);
                pass.draw_indirect(&self.near_raster.alloc, 0);
            }
            if self.world_visible {
                pass.set_pipeline(&pipelines.scene.particles);
                pass.draw(0..18, 0..self.opaque_particles());
                pass.set_pipeline(&pipelines.scene.objects);
                pass.set_vertex_buffer(0, self.instances.slice(..));
                pass.draw(0..18, 0..self.outside_count);
                if self.outside_count < self.instance_count {
                    pass.set_pipeline(&pipelines.scene.inside);
                    pass.draw(0..36, self.outside_count..self.instance_count);
                }
            }
        } else {
        if raster {
            // Its depth only orders faces; the world pass clears it again.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("near raster"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.raster_ids,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.and_then(|t| t.writes(4)),
                occlusion_query_set: None,
            });
            pass.set_pipeline(self.raster_pipeline.as_ref().expect("raster pipeline prepared"));
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_bind_group(1, &self.near_raster.geometry_group, &[]);
            pass.draw_indirect(&self.near_raster.alloc, 0);
        }
        if cache_active {
            self.cached_renderer.as_ref().unwrap().encode_prepare(encoder,&self.bind_group,&targets.hybrid_group,
                timer.map(|t|t.compute_writes(6)));
            let mut pass=scene_pass(encoder,targets,timer,"cached voxel geometry",true,0);
            self.cached_renderer.as_ref().unwrap().draw(&mut pass,&self.bind_group,&targets.hybrid_group);
        } else if self.world_visible && split {
            self.encode_split_lighting(encoder, targets, timer);
        } else if self.world_visible && accumulate {
            if seed_samples {
                {
                    // Every pixel gets its own current primary hit, including while the
                    // camera moves. The budgeted lighting passes refine this full image.
                    let mut pass = scene_pass(encoder, targets, timer, "full-resolution sample seed", true, 9);
                    pass.set_bind_group(0, &self.bind_group, &[]);
                    pass.set_pipeline(&self.sky_pipeline);
                    pass.draw(0..3, 0..1);
                    pass.set_pipeline(if smooth_active { self.smooth_fast_pipeline.as_ref().expect("smooth seed prepared") } else { &self.world_pipeline });
                    pass.draw(0..3, 0..1);
                    if !self.ray_cost {
                        if self.opaque_particles() > 0 {
                            pass.set_pipeline(&self.particle_pipeline);
                            pass.draw(0..18, 0..self.opaque_particles());
                        }
                        if self.instance_count > 0 {
                            pass.set_pipeline(&self.object_pipeline);
                            pass.set_vertex_buffer(0, self.instances.slice(..));
                            pass.draw(0..18, 0..self.outside_count);
                            if self.outside_count < self.instance_count {
                                pass.set_pipeline(&self.object_inside_pipeline);
                                pass.draw(0..36, self.outside_count..self.instance_count);
                            }
                        }
                    }
                }
                let color = |view| Some(wgpu::RenderPassColorAttachment {
                    view, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("seed full-resolution history"),
                    color_attachments: &[color(&targets.history_color), color(&targets.history_aux)],
                    depth_stencil_attachment: None, timestamp_writes: timer.and_then(|t| t.writes(10)), occlusion_query_set: None,
                });
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_bind_group(1, &targets.composite_group, &[]);
                pass.set_pipeline(&self.history_seed_pipeline);
                pass.draw(0..3, 0..1);
            }
            // A sparse batch never crosses a sweep boundary: every merged pixel
            // has the same number of previous samples and the same blend weight.
            let weight = 1.0 / (phase.min(SAMPLE_WINDOW) + 1) as f64;
            let load = wgpu::LoadOp::Load;
            let attachment = |view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })
            };
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("world (budgeted sample trace)"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment { view: &targets.sample_color, resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } }),
                        Some(wgpu::RenderPassColorAttachment { view: &targets.sample_aux, resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.sample_depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: timer.and_then(|t| t.writes(0)),
                    occlusion_query_set: None,
                });
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_pipeline(self.world_samples_pipeline.as_ref().expect("samples pipeline prepared"));
                let tiles_y = tiles / tiles_x;
                for batch_phase in 0..sample_count / tiles {
                    pass.set_viewport((batch_phase % 8 * tiles_x) as f32, (batch_phase / 8 * tiles_y) as f32,
                        tiles_x as f32, tiles_y as f32, 0.0, 1.0);
                    pass.draw(0..3, 0..1);
                }
            }
            {
                let sample_attachment = |view| Some(wgpu::RenderPassColorAttachment {
                    view, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("scene geometry (budgeted samples)"),
                    color_attachments: &[sample_attachment(&targets.sample_color), sample_attachment(&targets.sample_aux)],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.sample_depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: timer.and_then(|t| t.writes(1)),
                    occlusion_query_set: None,
                });
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_vertex_buffer(0, self.instances.slice(..));
                let pipelines = self.sample_scene.as_ref().expect("sample scene pipelines prepared");
                let tiles_y = tiles / tiles_x;
                if !self.ray_cost {
                    for batch_phase in 0..sample_count / tiles {
                        pass.set_viewport((batch_phase % 8 * tiles_x) as f32, (batch_phase / 8 * tiles_y) as f32,
                            tiles_x as f32, tiles_y as f32, 0.0, 1.0);
                        if self.opaque_particles() > 0 {
                            pass.set_pipeline(&pipelines.particles);
                            pass.draw(batch_phase * 18..(batch_phase + 1) * 18, 0..self.opaque_particles());
                        }
                        if self.instance_count > 0 {
                            pass.set_pipeline(&pipelines.objects);
                            pass.draw(batch_phase * 18..(batch_phase + 1) * 18, 0..self.outside_count);
                            if self.outside_count < self.instance_count {
                                pass.set_pipeline(&pipelines.inside);
                                pass.draw(batch_phase * 36..(batch_phase + 1) * 36, self.outside_count..self.instance_count);
                            }
                        }
                    }
                }
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("world (sample accumulation merge)"),
                    color_attachments: &[attachment(&targets.history_color), attachment(&targets.history_aux)],
                    depth_stencil_attachment: None,
                    timestamp_writes: timer.and_then(|t| t.writes(6)),
                    occlusion_query_set: None,
                });
                pass.set_blend_constant(wgpu::Color { r: weight, g: weight, b: weight, a: weight });
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_bind_group(1, &targets.merge_group, &[]);
                pass.set_pipeline(self.world_samples_merge_pipeline.as_ref().expect("sample merge prepared"));
                pass.draw(0..3, 0..1);
            }
            let mut pass = scene_pass(encoder, targets, timer, "world fill", true, 7);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);
            pass.set_bind_group(1, &targets.fill_group, &[]);
            pass.set_pipeline(self.world_fill_pipeline.as_ref().expect("progressive fill pipeline prepared"));
            pass.draw(0..3, 0..1);
        } else if self.world_visible && block > 1 {
            let history = |view, load| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })
            };
            let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("world (progressive trace)"),
                    color_attachments: &[
                        history(&targets.sample_color, clear),
                        history(&targets.sample_aux, clear),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: timer.and_then(|t| t.writes(0)),
                    occlusion_query_set: None,
                });
                // The sample targets fit 2x2 blocks; 4x4 blocks use their top-left part.
                let (w, h) = (internal.0.div_ceil(block), internal.1.div_ceil(block));
                pass.set_viewport(0.0, 0.0, w as f32, h as f32, 0.0, 1.0);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_pipeline(self.world_progressive_pipeline.as_ref().expect("progressive trace pipeline prepared"));
                pass.draw(0..3, 0..1);
            }
            {
                // Untraced pixels keep their earlier samples, so the history is loaded.
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("world (progressive merge)"),
                    color_attachments: &[
                        history(&targets.history_color, wgpu::LoadOp::Load),
                        history(&targets.history_aux, wgpu::LoadOp::Load),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_bind_group(1, &targets.merge_group, &[]);
                pass.set_pipeline(self.world_merge_pipeline.as_ref().expect("progressive merge pipeline prepared"));
                pass.draw(0..3, 0..1);
                if !edit_rects.is_empty() {
                    // After the merge, so these fresh pixels win over the sampled ones.
                    pass.set_pipeline(self.world_direct_pipeline.as_ref().expect("progressive edit pipeline prepared"));
                    for &[x, y, w, h] in &edit_rects {
                        pass.set_scissor_rect(x, y, w, h);
                        pass.draw(0..3, 1..2);
                    }
                }
            }
            let mut pass = scene_pass(encoder, targets, None, "world fill", true, 0);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);
            pass.set_bind_group(1, &targets.fill_group, &[]);
            pass.set_pipeline(self.world_fill_pipeline.as_ref().expect("progressive fill pipeline prepared"));
            pass.draw(0..3, 0..1);
        } else {
            let mut pass = scene_pass(encoder, targets, timer, "world", true, 0);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);
            if raster {
                pass.set_bind_group(1, &targets.hybrid_group, &[]);
                pass.set_pipeline(self.world_hybrid_pipeline.as_ref().expect("hybrid pipeline prepared"));
                pass.draw(0..3, 0..1);
            } else if self.world_visible {
                if smooth_active {
                    pass.set_pipeline(self.smooth_world_pipeline.as_ref().expect("smooth pipeline prepared"));
                } else {
                    pass.set_pipeline(self.full_world_pipeline.as_ref().unwrap_or(&self.world_pipeline));
                }
                pass.draw(0..3, 0..1);
            }
        }
        if cache_active && self.gi {
            self.cached_renderer.as_ref().unwrap().draw_gi(encoder,&targets.hdr,&self.bind_group,&targets.hybrid_group,
                timer.and_then(|t|t.writes(9)));
        }
        // The ray cost view shows primary rays only; rasterized boxes would cover them.
        if (self.world_visible || self.instance_count > 0) && !self.ray_cost && !accumulate && !split {
            let mut pass = scene_pass(encoder, targets, timer, "objects", false, 1);
            if self.opaque_particles() > 0 {
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_pipeline(self.full_scene_pipelines.as_ref().map_or(&self.particle_pipeline, |p| &p.particles));
                // Three camera-facing faces per cube (see vs_particle).
                pass.draw(0..18, 0..self.opaque_particles());
            }
            if self.instance_count > 0 {
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_pipeline(self.full_scene_pipelines.as_ref().map_or(&self.object_pipeline, |p| &p.objects));
                pass.set_vertex_buffer(0, self.instances.slice(..));
                pass.draw(0..18, 0..self.outside_count);
                if self.outside_count < self.instance_count {
                    pass.set_pipeline(self.full_scene_pipelines.as_ref().map_or(&self.object_inside_pipeline, |p| &p.inside));
                    pass.draw(0..36, self.outside_count..self.instance_count);
                }
            }
        }
        if !self.ray_cost {
            if let Some(models) = &self.models {
                let mut pass = scene_pass(encoder, targets, None, "glTF PBR models", false, 1);
                pass.set_bind_group(0, &self.bind_group, &[]);
                models.draw(&mut pass, camera.position);
            }
        }
        if self.world_visible && !self.ray_cost && self.dust && !self.dust_puffs.is_empty() {
            if let Some(pipeline) = &self.smoke_pipeline {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("smoke"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.hdr,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_bind_group(1, &targets.smoke_group, &[]);
                pass.draw(0..36, 0..self.dust_puffs.len() as u32);
            }
        }
        }
        if !self.ray_cost && !self.wireframe && !self.vortex_inputs.is_empty() {
            if let Some(vortices) = &self.vortices {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("vacuum vortex"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.hdr, resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    // A read-only depth attachment may also be sampled for soft intersections.
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth, depth_ops: None, stencil_ops: None,
                    }),
                    timestamp_writes: timer.and_then(|t| t.writes(11)), occlusion_query_set: None,
                });
                vortices.draw(&mut pass);
            }
        }
        // Draw the marker after all 3D geometry. Reversed depth selects a muted tint
        // where another surface is closer, without modifying the scene depth.
        if self.world_visible && !self.ray_cost && self.marker_count > 0 {
            let mut pass = scene_pass(encoder, targets, None, "dig marker overlay", false, 1);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_vertex_buffer(0, self.instances.slice(..));
            let range = self.instance_count..self.instance_count + self.marker_count;
            pass.set_pipeline(&self.marker_occluded_pipeline);
            pass.draw(0..36, range.clone());
            pass.set_pipeline(&self.marker_visible_pipeline);
            pass.draw(0..36, range);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.and_then(|t| t.writes(2)),
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_bind_group(1, &targets.composite_group, &[]);
            pass.draw(0..3, 0..1);
        }
        if self.feedback_map.is_none() && !self.feedback_pending {
            encoder.copy_buffer_to_buffer(
                &self.feedback,
                0,
                &self.feedback_readback,
                0,
                self.feedback.size(),
            );
            encoder.clear_buffer(&self.feedback, 0, None);
            self.feedback_pending = true;
        }
        if let Some(t) = timer {
            t.resolve_written(encoder);
            if accumulate {
                self.sample_budget.record(encoder, &t.resolve, sample_count, seed_samples);
            }
        }
        if cache_active {
            let c=self.cached_renderer.as_mut().unwrap();
            c.stats.clipmap_texels=self.clipmaps.updated_texels();
            c.finish(encoder,self.timer.as_ref().map(|t|&t.resolve));
        }
        if split {
            if let Some(lighting) = &mut self.sample_lighting { lighting.finish(); }
            self.sample_budget.stats.rays = sample_count;
            self.sample_budget.stats.pixels = internal.0 * internal.1;
            self.sample_budget.stats.completed_sweeps = light_frame.as_ref().unwrap().sample_index + 1;
        }
        if accumulate {
            self.sample_cursor += sample_count;
            self.sample_budget.stats.rays = sample_count;
            self.sample_budget.stats.pixels = internal.0 * internal.1;
            self.sample_budget.stats.completed_sweeps = phase;
        }
    }

    /// Flights always remain opaque voxel cubes, also when dust is enabled.
    fn opaque_particles(&self) -> u32 {
        self.particle_count
    }

    #[cfg(test)]
    fn split_lighting_ready(&self) -> bool {
        self.cached_traces[self.smooth_voxels as usize].geometry.is_some()
            && self.geometry_scene.is_some()
            && self.light_trace_pipeline.is_some()
            && self.light_history_pipeline.is_some()
            && self.light_compose_pipeline.is_some()
    }

    /// Split-lighting Samples: surface buffers at full resolution with sun visibility traced
    /// separately, so the lighting history never holds geometry. Timers: 0 surfaces, 6 sun
    /// rays, 9 lighting history, 7 composition (reported together as the world pass).
    fn encode_split_lighting(&self, encoder: &mut wgpu::CommandEncoder, targets: &Targets, timer: Option<&GpuTimer>) {
        let lighting = self.sample_lighting.as_ref().expect("lighting buffers created with the targets");
        let i = lighting.index;
        let surfaces = &lighting.geometry[i];
        let cleared = |view| Some(wgpu::RenderPassColorAttachment {
            view, resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("samples surface buffers"),
                color_attachments: &[cleared(&surfaces.base), cleared(&surfaces.normal), cleared(&surfaces.emission)],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &surfaces.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: timer.and_then(|t| t.writes(0)),
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_pipeline(self.cached_traces[self.smooth_voxels as usize].geometry.as_ref().expect("surface pipeline prepared"));
            pass.draw(0..3, 0..1);
            let scene = self.geometry_scene.as_ref().expect("surface scene pipelines prepared");
            if !self.ray_cost {
                if self.opaque_particles() > 0 {
                    pass.set_pipeline(&scene.particles);
                    pass.draw(0..18, 0..self.opaque_particles());
                }
                if self.instance_count > 0 {
                    pass.set_pipeline(&scene.objects);
                    pass.set_vertex_buffer(0, self.instances.slice(..));
                    pass.draw(0..18, 0..self.outside_count);
                    if self.outside_count < self.instance_count {
                        pass.set_pipeline(&scene.inside);
                        pass.draw(0..36, self.outside_count..self.instance_count);
                    }
                }
            }
        }
        let fullscreen = |encoder: &mut wgpu::CommandEncoder, label, view, index, pipeline: &Option<wgpu::RenderPipeline>, groups: &[&wgpu::BindGroup]| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label), color_attachments: &[cleared(view)], depth_stencil_attachment: None,
                timestamp_writes: timer.and_then(|t| t.writes(index)), occlusion_query_set: None,
            });
            pass.set_pipeline(pipeline.as_ref().expect("lighting pipeline prepared"));
            pass.set_bind_group(0, &self.bind_group, &[]);
            for (group, bind) in groups.iter().enumerate() {
                pass.set_bind_group(group as u32 + 1, *bind, &[]);
            }
            pass.draw(0..3, 0..1);
        };
        fullscreen(encoder, "samples sun visibility", &targets.sample_color, 6, &self.light_trace_pipeline,
            &[&lighting.geometry_group[i]]);
        fullscreen(encoder, "samples lighting history", &lighting.light[i], 9, &self.light_history_pipeline,
            &[&lighting.geometry_group[i], &lighting.history_group[i]]);
        let mut pass = scene_pass(encoder, targets, timer, "samples lighting compose", true, 7);
        pass.set_pipeline(self.light_compose_pipeline.as_ref().expect("lighting pipeline prepared"));
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_bind_group(1, &lighting.geometry_group[i], &[]);
        pass.set_bind_group(2, &self.lighting_layouts.empty_group, &[]);
        pass.set_bind_group(3, &lighting.compose_group[i], &[]);
        pass.draw(0..3, 0..1);
    }

    /// GPU time per pass of the most recently submitted frame. Blocks until the GPU is idle,
    /// so use it for benchmarks, not every frame. `None` without timestamp support.
    pub fn read_pass_times(&self, device: &wgpu::Device) -> Option<PassTimes> {
        let t = self.timer.as_ref()?;
        let slice = t.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::Wait).ok()?;
        rx.recv().ok()?.ok()?;
        let ticks: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        t.readback.unmap();
        let ms = |i: usize| ticks[i * 2 + 1].saturating_sub(ticks[i * 2]) as f32 * t.period / 1e6;
        Some(PassTimes {
            clipmaps: ms(3),
            world: ms(0),
            cache: ms(6),
            gi: ms(9),
            smooth: ms(8),
            objects: ms(1),
            composite: ms(2),
            vortex: ms(11),
            raster: ms(4),
            mesh: ms(5),
        })
    }

    /// Last sparse batch and its asynchronously measured GPU cost.
    pub fn samples_stats(&self) -> SamplesStats {
        self.sample_budget.stats
    }

    pub fn preparing(&self) -> bool {
        self.pending_scene_pipelines.is_some() || (self.dust && self.smoke_pipeline.is_none())
            || self.pending_mode_pipelines.is_some()
            || self.cached_renderer.as_ref().is_some_and(|c|c.preparing())
            || if self.smooth_voxels {self.smooth_world_pipeline.is_none()} else {self.full_world_pipeline.is_none()}
    }

    /// Rebuilds the near faces on the next frame, e.g. to time the mesh build.
    pub fn invalidate_near_raster(&mut self) {
        self.near_raster.invalidate();
    }

    /// Regions meshed for the last rendered frame.
    pub fn near_raster_meshed(&self) -> u32 {
        self.near_raster.meshed()
    }

    /// Blocking readback of the near face pool. Benchmarks only.
    pub fn near_raster_stats(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<RasterStats> {
        self.near_raster.stats(device, queue)
    }
}

/// Pass over the HDR scene target; the first one clears colour and depth, later ones load.
fn scene_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    targets: &Targets,
    timer: Option<&GpuTimer>,
    label: &str,
    clear: bool,
    index: u32,
) -> wgpu::RenderPass<'e> {
    let color_load = if clear {
        wgpu::LoadOp::Clear(wgpu::Color::BLACK)
    } else {
        wgpu::LoadOp::Load
    };
    let depth_load = if clear {
        wgpu::LoadOp::Clear(0.0)
    } else {
        wgpu::LoadOp::Load
    };
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &targets.hdr,
            resolve_target: None,
            ops: wgpu::Operations {
                load: color_load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &targets.depth,
            depth_ops: Some(wgpu::Operations {
                load: depth_load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: timer.and_then(|t| t.writes(index)),
        occlusion_query_set: None,
    })
}

fn create_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("object instances"),
        size: (capacity.max(1) * std::mem::size_of::<ObjectInstance>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_height_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    world: &World,
) -> (wgpu::TextureView, [f32; 4]) {
    let (res, data) = world.generator().height_data();
    let levels = max_mips(res, data);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("procedural moon silhouette"),
        size: wgpu::Extent3d {
            width: res,
            height: res,
            depth_or_array_layers: 6,
        },
        mip_level_count: levels.len() as u32 + 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write_height_level(queue, &texture, 0, res, data);
    for (m, (size, level)) in levels.iter().enumerate() {
        write_height_level(queue, &texture, m as u32 + 1, *size, level);
    }
    let (min, max) = world.generator().height_range_global();
    let terrain = [
        min,
        max,
        res as f32,
        world.generator().surface_material() as f32,
    ];
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (view, terrain)
}

/// D3D12 requires buffer-to-texture copy offsets to be multiples of 512 bytes.
const COPY_PLACEMENT_ALIGNMENT: u64 = 512;

/// True when `queue.write_texture` of all six faces at once places a face at an offset that
/// D3D12 rejects. wgpu stages each face as `rows_per_image` rows padded to 256 bytes, so a
/// 1 x 1 level puts the second face at byte 256.
fn faces_misaligned_in_one_write(size: u32) -> bool {
    let row_pitch = (size as u64 * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64);
    (row_pitch * size as u64) % COPY_PLACEMENT_ALIGNMENT != 0
}

/// Uploads one mip level of the six-face `R32Float` height map; `texels` holds the faces back to back.
/// NOTE: a misaligned level is written face by face; each write then starts at offset 0.
fn write_height_level(queue: &wgpu::Queue, texture: &wgpu::Texture, mip_level: u32, size: u32, texels: &[f32]) {
    let layout = wgpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(size * 4),
        rows_per_image: Some(size),
    };
    let faces_at_once = !faces_misaligned_in_one_write(size);
    let (writes, depth) = if faces_at_once { (1, 6) } else { (6, 1) };
    let face_texels = size as usize * size as usize;
    for write in 0..writes {
        let range = if faces_at_once { 0..texels.len() } else { write * face_texels..(write + 1) * face_texels };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level,
                origin: wgpu::Origin3d { x: 0, y: 0, z: if faces_at_once { 0 } else { write as u32 } },
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&texels[range]),
            layout,
            wgpu::Extent3d { width: size, height: size, depth_or_array_layers: depth },
        );
    }
}

/// Maximum pyramid of the six `res`² height-map faces, mip 1 upwards: (edge, texels). Each
/// texel covers its 2 x 2 children; the last row and column of an odd level also take the
/// leftover child, so every base texel is covered. Lets rays skip empty space.
fn max_mips(res: u32, base: &[f32]) -> Vec<(u32, Vec<f32>)> {
    let mut levels: Vec<(u32, Vec<f32>)> = Vec::new();
    let mut size = res;
    while size > 1 {
        let child: &[f32] = levels.last().map_or(base, |(_, l)| l.as_slice());
        let next = size / 2;
        let mut level = vec![0f32; (next * next * 6) as usize];
        for face in 0..6 {
            for y in 0..next {
                let y1 = if y == next - 1 { size } else { y * 2 + 2 };
                for x in 0..next {
                    let x1 = if x == next - 1 { size } else { x * 2 + 2 };
                    let mut highest = f32::MIN;
                    for cy in y * 2..y1 {
                        for cx in x * 2..x1 {
                            highest = highest.max(child[((face * size + cy) * size + cx) as usize]);
                        }
                    }
                    level[((face * next + y) * next + x) as usize] = highest;
                }
            }
        }
        levels.push((next, level));
        size = next;
    }
    levels
}

fn material_render_flag(material: &vi_core::Material) -> f32 {
    if material.invisible && material.id != vi_core::AIR {
        2.0
    } else if matches!(material.name.as_str(), "glow" | "spark" | "tool_marker") {
        1.0
    } else if material.name.starts_with("asteroid_rock") {
        // Objects shader tiles a 4x4-texel rock texture per voxel over it; the albedo stays the base colour.
        -2.0
    } else if matches!(
        material.state,
        MaterialState::Solid | MaterialState::Granular
    ) {
        -1.0
    } else {
        0.0
    }
}

/// 256 vec4 entries: linear RGB albedo; w = -2 rough rock object, -1 natural surface, 1 self-lit, 2 invisible.
fn create_material_buffer(device: &wgpu::Device, registry: &MaterialRegistry) -> wgpu::Buffer {
    let mut data = vec![[0.0f32; 4]; 256];
    for m in registry.iter() {
        let flag = material_render_flag(m);
        data[m.id as usize] = [m.color[0], m.color[1], m.color[2], flag];
    }
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("materials"),
        size: (data.len() * 16) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: true,
    });
    buffer
        .slice(..)
        .get_mapped_range_mut()
        .copy_from_slice(bytemuck::cast_slice(&data));
    buffer.unmap();
    buffer
}

/// Moon fog profile: 25 metres at the default 1024-voxel radius.
/// Keep the reference fixed so changing planet size scales the visible distance.
fn moon_fog_distance_m(radius_voxels: f32) -> f32 {
    25.0 * radius_voxels / 1024.0
}

#[cfg(test)]
mod tests {
    #[test]
    fn moon_fog_distance_scales_with_planet_radius() {
        assert_eq!(super::moon_fog_distance_m(1024.0), 25.0);
        assert_eq!(super::moon_fog_distance_m(512.0), 12.5);
        assert_eq!(super::moon_fog_distance_m(2048.0), 50.0);
    }

    use super::*;

    #[test]
    fn timer_resolve_excludes_unwritten_queries_and_aligns_destinations() {
        assert_eq!(timer_resolves(0).count(), 0);
        // Startup omits raster/mesh, progressive merge/fill and Samples passes.
        let active = [0, 1, 2, 3, 8, 11];
        let mask = active.iter().fold(0, |mask, pass| mask | (1 << pass));
        let plan: Vec<_> = timer_resolves(mask).collect();
        assert_eq!(plan.len(), active.len());
        for ((queries, aligned, packed), pass) in plan.into_iter().zip(active) {
            assert_eq!(queries, pass * 2..pass * 2 + 2);
            assert_eq!(aligned % wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT, 0);
            assert_eq!(packed, pass as u64 * TIMER_PAIR_BYTES);
            assert!(aligned + TIMER_PAIR_BYTES <= TIMED_PASSES as u64 * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT);
            assert!(packed + TIMER_PAIR_BYTES <= TIMESTAMPS as u64 * wgpu::QUERY_SIZE as u64);
        }
    }

    #[test]
    #[ignore = "requires a native GPU; validates sparse Vulkan queries and clears skipped timings"]
    fn vulkan_sparse_timer_queries_survive_pass_changes() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let timer = GpuTimer::new(&gpu.device, &gpu.queue).expect("GPU must support timestamp queries");
        for active in [&[3u32][..], &[0, 1, 2, 3, 8], &[0, 2, 10, 11], &[]] {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            for &pass in active {
                let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sparse timer regression"),
                    timestamp_writes: Some(timer.compute_writes(pass)),
                });
            }
            timer.resolve_written(&mut encoder);
            assert_eq!(timer.written.get(), 0, "query mask must be per frame");
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            timer.readback.slice(..).map_async(wgpu::MapMode::Read, move |result| { tx.send(result).unwrap(); });
            gpu.device.poll(wgpu::PollType::Wait).unwrap();
            rx.recv().unwrap().unwrap();
            {
                let bytes = timer.readback.slice(..).get_mapped_range();
                let ticks: &[u64] = bytemuck::cast_slice(&bytes);
                for pass in 0..TIMED_PASSES {
                    let pair = &ticks[pass as usize * 2..pass as usize * 2 + 2];
                    if active.contains(&pass) {
                        assert!(pair[0] > 0 && pair[1] >= pair[0], "missing timestamps for {pass}: {pair:?}");
                    } else {
                        assert_eq!(pair, &[0, 0], "stale timestamps for skipped pass {pass}");
                    }
                }
            }
            timer.readback.unmap();
        }
    }

    #[test]
    #[ignore = "requires a native GPU; renders placement ghost shapes"]
    fn placement_ghosts_render_distinct_orange_shapes() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(32);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("placement ghost test"),
            size: wgpu::Extent3d { width: 192, height: 192, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, texture.format(), &world);
        let aim = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 25.0);
        let camera = Camera { position: aim + Vec3::new(12.0, 10.0, 18.0),
            forward: Vec3::new(-12.0, -10.0, -18.0).normalize(), up: Vec3::Y, fov_y: 50f32.to_radians() };
        let mut parts = [[0.0; 4]; 64];
        parts[0] = [0.0, 0.0, 0.0, 2.5];
        let mut scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: Vec3::Y, sun_intensity: 1.0, sun_visibility: 1.0,
            earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, highlight: None,
            preview: Some(PreviewBox { center: aim, half_extents: Vec3::splat(2.5), rotation: Quat::IDENTITY,
                valid: true, kind: PreviewKind::Block, parts }),
            show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5 };
        let mut images = Vec::new();
        for kind in [PreviewKind::Block, PreviewKind::Conveyor, PreviewKind::Drill, PreviewKind::HoverDrill, PreviewKind::Elevator, PreviewKind::Generator] {
            scene.preview.as_mut().unwrap().kind = kind;
            for _ in 0..4 {
                renderer.sync(&gpu.device, &gpu.queue, &mut world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (192, 192), &camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::Wait).unwrap();
            }
            let image = crate::read_texture_rgba8(&gpu, &texture).unwrap();
            assert!(image.chunks_exact(4).any(|p| p[0] > p[2].saturating_add(30) && p[0] > p[1].saturating_add(10)), "ghost should be orange: {kind:?}");
            assert!(images.iter().all(|previous| previous != &image), "ghost should differ: {kind:?}");
            images.push(image);
        }
    }

    #[test]
    #[ignore = "requires a native GPU; validates wireframe triangles and mode transitions"]
    fn wireframe_is_monochrome_and_independent_of_lighting_modes() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(32);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wireframe regression"),
            size: wgpu::Extent3d { width: 256, height: 256, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, texture.format(), &world);
        let aim = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 8.0);
        let camera = Camera { position: aim + Vec3::new(10.0, 10.0, 20.0),
            forward: Vec3::new(-10.0, -10.0, -20.0).normalize(), up: Vec3::Y, fov_y: 70f32.to_radians() };
        let scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: Vec3::Y, sun_intensity: 1.0, sun_visibility: 1.0,
            earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, highlight: None, preview: None,
            show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5 };
        renderer.set_objects(&gpu.device, &gpu.queue, &[ObjectInstance {
            center: aim.to_array(), block: 0.0, half_extents: [4.0; 3],
            material: world.materials().require("regolith").unwrap() as u32,
            rotation: Quat::IDENTITY.to_array(),
        }]);
        let draw = |renderer: &mut VoxelRenderer, world: &mut World| {
            for _ in 0..4 {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (256, 256), &camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::Wait).unwrap();
            }
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        renderer.wireframe = true;
        let wire = draw(&mut renderer, &mut world);
        assert!(wire.chunks_exact(4).all(|p| p[0] == p[1] && p[1] == p[2]), "wireframe contains material or sky colors");
        assert!(wire.chunks_exact(4).filter(|p| p[0] > 180).count() > 100, "no visible triangle edges");
        assert!(wire.chunks_exact(4).filter(|p| p[0] < 10).count() > 1000, "triangle interiors must remain transparent");
        renderer.progressive = PROGRESSIVE_SAMPLES;
        renderer.smooth_voxels = true;
        renderer.fog_density = 1.0;
        let smooth_wire = draw(&mut renderer, &mut world);
        assert!(smooth_wire.chunks_exact(4).all(|p| p[0] == p[1] && p[1] == p[2]));
        renderer.wireframe = false;
        renderer.progressive = 1;
        renderer.smooth_voxels = false;
        let normal = draw(&mut renderer, &mut world);
        assert_ne!(wire, normal, "normal view failed to resume");
        renderer.wireframe = true;
        let returned = draw(&mut renderer, &mut world);
        assert!(returned.chunks_exact(4).all(|p| p[0] == p[1] && p[1] == p[2]));
        if let Ok(path) = std::env::var("VI_WIREFRAME_CAPTURE") { std::fs::write(path, returned).unwrap(); }
    }

    #[test]
    fn height_map_levels_that_break_d3d12_copy_alignment_are_written_per_face() {
        // 1 x 1: one 256-byte row per face -> second face at offset 256.
        assert!(faces_misaligned_in_one_write(1));
        assert!(faces_misaligned_in_one_write(3));
        for size in [2, 4, 64, 2048] {
            assert!(!faces_misaligned_in_one_write(size), "size {size}");
        }
    }

    #[test]
    fn dust_emission_is_bounded_and_does_not_change_voxel_flights() {
        let mut world = vi_world::test_util::small_world(32);
        let material = world.materials().require("regolith").unwrap();
        for x in 0..4096 { world.fly(IVec3::new(x, 0, 0), IVec3::new(x, 1, 0), material, 4); }
        let before = world.flights().len();
        let mut puffs = Vec::new();
        emit_dust(&mut puffs, world.flights(), world.materials(), 0.0);
        assert!(!puffs.is_empty() && puffs.len() <= 48);
        for _ in 0..100 { emit_dust(&mut puffs, world.flights(), world.materials(), 0.0); }
        assert_eq!(puffs.len(), MAX_DUST_PUFFS);
        assert_eq!(world.flights().len(), before);
        world.advance_flights();
        let mut aged = Vec::new();
        emit_dust(&mut aged, world.flights(), world.materials(), 0.1);
        assert!(aged.is_empty(), "long flights must not emit the same puff each tick");
    }

    #[test]
    #[ignore = "requires a native GPU; checks fog start distance and extinction in the final image"]
    fn fog_respects_start_distance_density_and_diagnostics() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let (width, height) = (320, 180);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fog regression"), size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, texture.format(), &world, gpu.pipeline_cache.clone());
        renderer.shadows = ShadowMode::Off;
        renderer.dust = false;
        let up = Vec3::new(0.2, 1.0, 0.1).normalize();
        let ground = world.center() + up * world.generator().surface_radius(up);
        let north = up.cross(Vec3::X).normalize();
        let camera = Camera { position: ground + up * 18.0, forward: (north - up * 0.3).normalize(), up, fov_y: 70f32.to_radians() };
        let scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::Y, sun_intensity: 1.0, sun_visibility: 0.0, earth_dir: Vec3::Z,
            earth_radius: 0.02, earth_rotation: 0.0, highlight: None, preview: None, show_flagged_chunks: false,
            time: 0.0, tick_alpha: 0.5,
        };
        let draw = |renderer: &mut VoxelRenderer, world: &mut World, frames: u32| {
            renderer.wait_for_active_pipelines(&gpu.device);
            for _ in 0..frames {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (width, height), &camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::Wait).unwrap();
            }
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        renderer.fog_density = 0.0;
        let clear = draw(&mut renderer, &mut world, 64);
        renderer.fog_density = 0.5;
        renderer.fog_distance_m = 1000.0;
        let distant = draw(&mut renderer, &mut world, 4);
        assert!(clear == distant, "fog changed geometry in front of its start distance");
        renderer.fog_distance_m = 0.0;
        let fog = draw(&mut renderer, &mut world, 4);
        renderer.fog_density = 1.0;
        let dense = draw(&mut renderer, &mut world, 4);
        let difference = |a: &[u8], b: &[u8]| a.iter().zip(b).map(|(a, b)| a.abs_diff(*b) as u64).sum::<u64>();
        let light = difference(&clear, &fog);
        let heavy = difference(&clear, &dense);
        println!("fog image difference: density 0.5 = {light}, density 1.0 = {heavy}");
        assert!(light > 10000 && heavy > light, "density must visibly and monotonically increase fog");
        renderer.fog_color = [0.02, 0.10, 0.8];
        let blue = draw(&mut renderer, &mut world, 4);
        let blue_pixels = blue.chunks_exact(4).filter(|p| p[2] > p[0].saturating_add(10)).count();
        assert!(blue_pixels > 1000 && blue != dense, "selected fog color must appear in the rendered volume");
        println!("fog color: {blue_pixels} blue-tinted pixels");
        renderer.ray_cost = true;
        let diagnostic = draw(&mut renderer, &mut world, 1);
        renderer.fog_density = 0.0;
        assert!(diagnostic == draw(&mut renderer, &mut world, 1), "fog must not obscure diagnostics");
        if let Ok(dir) = std::env::var("VI_FOG_CAPTURE") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            for (name, image) in [("clear", clear), ("fog", fog), ("dense", dense), ("blue", blue)] {
                std::fs::write(dir.join(format!("{name}-{width}x{height}.rgba")), image).unwrap();
            }
        }
    }

    #[test]
    #[ignore = "requires a native GPU; checks dust alongside cubes in every rendering mode"]
    fn dust_complements_voxels_independently_of_smooth() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let material = world.materials().require("regolith").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 32.0)).floor().as_ivec3();
        for z in -2..=2 { for x in -2..=2 {
            world.fly(base + IVec3::new(x * 2, 1, z * 2), base + IVec3::new(x * 2, 3, z * 2), material, 4);
        } }
        let flights = world.flights().to_vec();
        let (width, height) = (320, 180);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dust regression"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, texture.format(), &world, gpu.pipeline_cache.clone());
        renderer.shadows = ShadowMode::Off;
        let aim = base.as_vec3() + Vec3::Y * 2.0;
        let position = aim + Vec3::new(10.0, 6.0, 20.0);
        let camera = Camera { position, forward: (aim - position).normalize(), up: Vec3::Y, fov_y: 60f32.to_radians() };
        let mut scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::Y, sun_intensity: 1.0, sun_visibility: 0.0, earth_dir: Vec3::Z,
            earth_radius: 0.02, earth_rotation: 0.0, highlight: None, preview: None, show_flagged_chunks: false,
            time: 0.0, tick_alpha: 0.5,
        };
        let draw = |renderer: &mut VoxelRenderer, world: &mut World, scene: &SceneParams| {
            renderer.wait_for_active_pipelines(&gpu.device);
            for _ in 0..32 {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (width, height), &camera, scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::Wait).unwrap();
            }
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        let capture = std::env::var("VI_DUST_CAPTURE").ok().map(std::path::PathBuf::from);
        if let Some(dir) = &capture { std::fs::create_dir_all(dir).unwrap(); }
        for mode in [1, PROGRESSIVE_SAMPLES, 2, 4] { for smooth in [false, true] {
            renderer.progressive = mode;
            renderer.smooth_voxels = smooth;
            renderer.dust = false;
            scene.time = 0.0;
            let cubes = draw(&mut renderer, &mut world, &scene);
            assert_eq!(renderer.opaque_particles(), 25);
            renderer.dust = true;
            world.set_flights(flights.clone());
            draw(&mut renderer, &mut world, &scene);
            scene.time = 0.2;
            let dust = draw(&mut renderer, &mut world, &scene);
            assert_eq!(renderer.opaque_particles(), 25, "dust must preserve every cube");
            assert!(!renderer.dust_puffs.is_empty());
            let changed = cubes.chunks_exact(4).zip(dust.chunks_exact(4))
                .filter(|(a, b)| (0..3).any(|i| a[i].abs_diff(b[i]) > 1)).count();
            println!("mode {mode}, Smooth {smooth}: {changed} dust pixels alongside 25 cubes");
            assert!(changed > 10, "dust must be visible alongside the cubes");
            if let Some(dir) = &capture {
                for (name, image) in [("cubes", &cubes), ("dust", &dust)] {
                    std::fs::write(dir.join(format!("mode{mode}-smooth{}-{name}-{width}x{height}.rgba", smooth as u8)), image).unwrap();
                }
            }
            scene.time = DUST_LIFETIME + 0.1;
            let expired = draw(&mut renderer, &mut world, &scene);
            assert!(renderer.dust_puffs.is_empty());
            let error = cubes.iter().zip(&expired).map(|(a, b)| a.abs_diff(*b) as u64).sum::<u64>() as f64 / cubes.len() as f64;
            println!("mode {mode}, Smooth {smooth}: expired dust image difference {error:.4}");
            assert!(error < 0.5, "expired dust must leave the opaque scene unchanged (difference {error})");
        } }
    }

    fn progressive_test_view() -> ProgressiveView {
        ProgressiveView {
            camera: Camera {
                position: Vec3::new(32000.0, 40000.0, 32000.0),
                forward: Vec3::NEG_Z,
                up: Vec3::Y,
                fov_y: 75f32.to_radians(),
            },
            internal: (1920, 1080),
            block: 4,
            debug_flags: 0,
            shadows: ShadowMode::Hard,
            lighting: Vec4::ZERO,
            world_revision: 0,
        }
    }

    #[test]
    fn edit_rects_cover_only_the_projected_chunk() {
        let dims = 4;
        let internal = (1920, 1080);
        // Chunk 0 of region 0 spans voxels 0..8; the camera looks at it from 64 voxels away.
        let camera = Vec3::new(4.0, 4.0, 72.0);
        let view = Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let aspect = internal.0 as f32 / internal.1 as f32;
        let view_proj = Mat4::perspective_infinite_reverse_rh(75f32.to_radians(), aspect, NEAR) * view;
        let rects = edit_rects(&[(0, 1)], dims, camera, view_proj, internal);
        assert!(!rects.is_empty());
        let centre = (internal.0 / 2, internal.1 / 2);
        assert!(rects.iter().any(|&[x, y, w, h]| (x..x + w).contains(&centre.0) && (y..y + h).contains(&centre.1)));
        let area: u32 = rects.iter().map(|r| r[2] * r[3]).sum();
        assert!(area < internal.0 * internal.1 / 8, "a small chunk must not retrace the screen: {area}");
        // Behind the camera: nothing to retrace.
        let behind = Vec3::new(4.0, 4.0, -64.0);
        assert!(edit_rects(&[(0, 1)], dims, behind, view_proj, internal).is_empty());
        // Camera inside the chunk: the whole screen.
        let inside = edit_rects(&[(0, 1)], dims, Vec3::splat(4.0), view_proj, internal);
        assert_eq!(inside, vec![[0, 0, internal.0, internal.1]]);
    }

    fn idle_camera_forward(heading: &mut Vec3) -> Vec3 {
        let up = Vec3::Y;
        // Same tangent projection and zero-input yaw as Player::update. Some headings
        // oscillate between neighbouring f32 values indefinitely, even at a fixed spot.
        *heading = (*heading - up * heading.dot(up)).normalize();
        *heading = (*heading * 1.0 + heading.cross(up) * 0.0).normalize();
        *heading = (*heading - up * heading.dot(up)).normalize();
        (*heading * (-0.1_f32).cos() + up * (-0.1_f32).sin()).normalize()
    }

    #[test]
    fn progressive_view_accepts_idle_camera_roundoff() {
        let up = Vec3::Y;
        let yaw = 10.0 * std::f32::consts::TAU / 65536.0;
        let mut heading = up.any_orthonormal_vector() * yaw.cos()
            + up.any_orthonormal_vector().cross(up) * yaw.sin();
        let mut reference: Option<ProgressiveView> = None;
        let mut previous = Vec3::ZERO;
        let mut changes = 0;
        for frame in 0..128 {
            let mut view = progressive_test_view();
            view.camera.forward = idle_camera_forward(&mut heading);
            if frame >= 96 && view.camera.forward != previous {
                changes += 1;
            }
            previous = view.camera.forward;
            let reference = reference.get_or_insert(view);
            assert!(reference.matches(&view), "stationary camera invalidated frame {frame}");
        }
        assert!(changes > 16, "fixture must reproduce persistent camera jitter");

        let reference = progressive_test_view();
        let mut rounded = reference;
        rounded.camera.position.x = f32::from_bits(rounded.camera.position.x.to_bits() + 1);
        rounded.camera.up.x += f32::EPSILON;
        assert!(reference.matches(&rounded), "eye position and up vector can round too");
    }

    #[test]
    fn progressive_view_rejects_real_motion_and_setting_changes() {
        let reference = progressive_test_view();
        for change in 0..8 {
            let mut view = reference;
            match change {
                0 => view.camera.position.x += 0.15,
                1 => view.camera.forward.x += 0.003,
                2 => view.camera.up.x += 0.003,
                3 => view.camera.fov_y += 0.01,
                4 => view.internal.0 -= 1,
                5 => view.block = 2,
                6 => view.debug_flags = 2,
                _ => view.shadows = ShadowMode::Off,
            }
            assert!(!reference.matches(&view), "change {change} must invalidate history");
        }
        // Compare to the last invalidated view, not the previous frame: tiny movements
        // must eventually accumulate into a reset instead of reusing history forever.
        let mut view = reference;
        for _ in 0..1000 {
            view.camera.forward.x += 1e-5;
        }
        assert!(!reference.matches(&view));
    }

    #[test]
    #[ignore = "requires a native GPU; checks progressive convergence under idle camera jitter"]
    fn progressive_render_completes_phases_despite_camera_roundoff() {
        let gpu = pollster::block_on(crate::Gpu::new(
            crate::GraphicsBackend::Vulkan.instance(), None,
        )).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("progressive camera regression"),
            size: wgpu::Extent3d { width: 128, height: 128, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new(
            &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world,
        );
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        let scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::Y,
            sun_intensity: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02, earth_rotation: 0.0,
            highlight: None,
            preview: None,
            show_flagged_chunks: false,
            time: 0.0,
            tick_alpha: 1.0,
        };
        let mut camera = progressive_test_view().camera;
        camera.position = world.center() + Vec3::Y * 66.0;
        let draw = |renderer: &mut VoxelRenderer, camera: &Camera| {
            renderer.wait_for_active_pipelines(&gpu.device);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (128, 128), camera, &scene);
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::Wait).unwrap();
        };
        for block in [2, 4] {
            renderer.progressive = block;
            let yaw = 10.0 * std::f32::consts::TAU / 65536.0;
            let mut heading = Vec3::new(yaw.sin(), 0.0, -yaw.cos());
            let mut stamp = 0;
            for frame in 0..block * block * 3 {
                camera.forward = idle_camera_forward(&mut heading);
                draw(&mut renderer, &camera);
                if frame == 0 { stamp = renderer.progressive_stamp; }
                assert_eq!(renderer.progressive_stamp, stamp, "unexpected reset at frame {frame}");
                assert_eq!(renderer.progressive_phase, frame % (block * block));
            }
            renderer.shadows = if renderer.shadows == ShadowMode::Hard { ShadowMode::Off } else { ShadowMode::Hard };
            draw(&mut renderer, &camera);
            assert_ne!(renderer.progressive_stamp, stamp, "changing shadows must reset history");
            assert_eq!(renderer.progressive_phase, 0);
            stamp = renderer.progressive_stamp;
            for phase in 1..block * block {
                draw(&mut renderer, &camera);
                assert_eq!(renderer.progressive_stamp, stamp);
                assert_eq!(renderer.progressive_phase, phase);
            }
            camera.forward = Quat::from_rotation_y(0.01) * camera.forward;
            draw(&mut renderer, &camera);
            assert_ne!(renderer.progressive_stamp, stamp, "real rotation must reset history");
            assert_eq!(renderer.progressive_phase, 0);
            println!("progressive {block}x{block}: three complete cycles without a spurious reset; shadow changes and real rotation reset history");
        }
        let pixels = crate::read_texture_rgba8(&gpu, &texture).unwrap();
        assert!(pixels.chunks_exact(4).any(|p| p[0] > 0 || p[1] > 0 || p[2] > 0));
    }

    #[test]
    #[ignore = "requires a native GPU; compares rasterized and traced primary hits"]
    fn near_raster_matches_tracing_after_incremental_edits() {
        let gpu = pollster::block_on(crate::Gpu::new(
            crate::GraphicsBackend::Vulkan.instance(), None,
        )).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let size = 256;
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("near raster regression"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new(
            &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world,
        );
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        let scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::new(0.4, 1.0, 0.3).normalize(),
            sun_intensity: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02, earth_rotation: 0.0,
            highlight: None,
            preview: None,
            show_flagged_chunks: false,
            time: 0.0,
            tick_alpha: 1.0,
        };
        let mut camera = progressive_test_view().camera;
        camera.position = world.center() + Vec3::new(0.0, 90.0, 40.0);
        camera.forward = Vec3::new(0.0, -1.0, -0.6).normalize();
        camera.up = Vec3::Y;
        let frame = |renderer: &mut VoxelRenderer, world: &mut World, radius: f32| {
            renderer.raster_near = radius;
            renderer.wait_for_active_pipelines(&gpu.device);
            renderer.sync(&gpu.device, &gpu.queue, world);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (size, size), &camera, &scene);
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::Wait).unwrap();
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        let differing = |a: &[u8], b: &[u8]| {
            a.chunks_exact(4).zip(b.chunks_exact(4))
                .filter(|(p, q)| (0..3).any(|i| p[i].abs_diff(q[i]) > 16))
                .count() as f32 / (size * size) as f32
        };
        let traced = frame(&mut renderer, &mut world, 0.0);
        let rasterized = frame(&mut renderer, &mut world, 256.0);
        let full = renderer.near_raster_stats(&gpu.device, &gpu.queue).unwrap();
        assert!(full.faces > 0 && !full.overflow, "{full:?}");
        assert!(differing(&traced, &rasterized) < 0.005, "full build differs from tracing");

        // Exercise a sphere cutting through visible terrain, then one entirely above it.
        // Region/travel margins must not change the image or leak far raster hits.
        for radius in [48.0, 8.0] {
            let bounded = frame(&mut renderer, &mut world, radius);
            assert!(differing(&traced, &bounded) < 0.005, "radius {radius} differs from tracing");
        }
        renderer.ray_cost = true;
        let outside = frame(&mut renderer, &mut world, 8.0);
        assert_eq!(outside.chunks_exact(4).filter(|p| p[0] < 20 && p[1] > 60 && p[2] > 80).count(), 0,
            "terrain outside the near sphere must be traced");
        renderer.ray_cost = false;
        frame(&mut renderer, &mut world, 256.0);

        // A raised block and a pit, then an incremental update of the touched regions only.
        let basalt = world.materials().require("basalt").unwrap();
        let c = world.center().as_ivec3();
        for x in -6..6 { for z in -6..6 {
            for y in 0..90 { if world.get(c + IVec3::new(x + 12, y, z)) == vi_core::AIR { world.set(c + IVec3::new(x + 12, y, z), basalt); break; } }
            for y in (0..90).rev() { if world.get(c + IVec3::new(x - 12, y, z)) != vi_core::AIR { world.set(c + IVec3::new(x - 12, y, z), vi_core::AIR); world.set(c + IVec3::new(x - 12, y - 1, z), vi_core::AIR); break; } }
            for y in 0..8 { world.set(c + IVec3::new(x + 12, 66 + y, z), basalt); }
        } }
        let edited = frame(&mut renderer, &mut world, 256.0);
        let meshed = renderer.near_raster_meshed();
        assert!(meshed > 0 && meshed < full.regions, "{meshed} of {} regions meshed", full.regions);
        assert!(differing(&rasterized, &edited) > 0.001, "the edit must be visible");
        let edited_traced = frame(&mut renderer, &mut world, 0.0);
        assert!(differing(&edited_traced, &edited) < 0.005, "incremental update differs from tracing");
        // The ray cost view marks rasterized hits teal; without them the comparison is vacuous.
        renderer.ray_cost = true;
        let cost = frame(&mut renderer, &mut world, 256.0);
        let teal = cost.chunks_exact(4).filter(|p| p[0] < 20 && p[1] > 60 && p[2] > 80).count();
        assert!(teal as f32 > 0.2 * (size * size) as f32, "only {teal} rasterized pixels");
        println!("near raster: {} regions, {} faces, {teal} rasterized pixels; edit re-meshed {meshed} regions", full.regions, full.faces);
    }

    #[test]
    #[ignore = "requires a native GPU; verifies actual toroidal cache contents"]
    fn clipmaps_incremental_motion_and_edits_match_a_full_rebuild() {
        let gpu = pollster::block_on(crate::Gpu::new(
            crate::GraphicsBackend::Vulkan.instance(),
            None,
        ))
        .unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target_texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("clipmap regression"),
            size: wgpu::Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = target_texture.create_view(&Default::default());
        let mut camera = Camera {
            position: world.center() + Vec3::new(0.0, 80.0, 0.0),
            forward: Vec3::Z,
            up: Vec3::Y,
            fov_y: 70f32.to_radians(),
        };
        let scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::Y,
            sun_intensity: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02, earth_rotation: 0.0,
            highlight: None,
            preview: None,
            show_flagged_chunks: false,
            time: 0.0,
            tick_alpha: 1.0,
        };
        let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, format, &world);
        let draw = |renderer: &mut VoxelRenderer, world: &mut World, camera: &Camera| {
            renderer.wait_for_active_pipelines(&gpu.device);
            renderer.sync(&gpu.device, &gpu.queue, world);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &target,
                (128, 128),
                camera,
                &scene,
            );
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::Wait).unwrap();
        };
        let read = |renderer: &VoxelRenderer| {
            let extent = renderer.clipmaps.texture.size();
            let size = extent.width as u64
                * extent.height as u64
                * extent.depth_or_array_layers as u64
                * 8;
            let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("clipmap test readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &renderer.clipmaps.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(extent.width * 8),
                        rows_per_image: Some(extent.height),
                    },
                },
                extent,
            );
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    tx.send(result).unwrap();
                });
            gpu.device.poll(wgpu::PollType::Wait).unwrap();
            rx.recv().unwrap().unwrap();
            let data = buffer.slice(..).get_mapped_range().to_vec();
            buffer.unmap();
            data
        };
        draw(&mut renderer, &mut world, &camera);
        let pixels = crate::read_texture_rgba8(&gpu, &target_texture).unwrap();
        assert!(
            pixels
                .chunks_exact(4)
                .any(|p| p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]) > 40),
            "the Earth disk must remain visible with the volume pipeline"
        );
        let before = read(&renderer);
        // Air -> rock, rock -> air, then a negative-coordinate move and a teleport.
        let edit = world.center().as_ivec3() + IVec3::new(0, 68, 0);
        world.set(edit, world.materials().require("basalt").unwrap());
        world.set(
            world.center().as_ivec3() + IVec3::new(0, 60, 0),
            vi_core::AIR,
        );
        draw(&mut renderer, &mut world, &camera);
        assert_ne!(
            before,
            read(&renderer),
            "dirty regions must invalidate density and materials"
        );
        for delta in [Vec3::new(-80.0, 24.0, 48.0), -Vec3::splat(1024.0)] {
            camera.position += delta;
            draw(&mut renderer, &mut world, &camera);
            let incremental = read(&renderer);
            let mut fresh = VoxelRenderer::new(&gpu.device, &gpu.queue, format, &world);
            draw(&mut fresh, &mut world, &camera);
            let rebuilt = read(&fresh);
            let differences = incremental
                .iter()
                .zip(&rebuilt)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(
                differences, 0,
                "incremental cache differs from a complete rebuild after {delta:?}"
            );
        }
    }

    #[test]
    #[ignore = "requires a native GPU; checks near/far geometry independently of residency"]
    fn terrain_lod_depends_on_camera_not_residency() {
        let gpu = pollster::block_on(crate::Gpu::new(
            crate::GraphicsBackend::Vulkan.instance(),
            None,
        ))
        .unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("LOD regression"),
            size: wgpu::Extent3d {
                width: 128,
                height: 128,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            &world,
        );
        renderer.ray_cost = true;
        let scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::Y,
            sun_intensity: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02, earth_rotation: 0.0,
            highlight: None,
            preview: None,
            show_flagged_chunks: false,
            time: 0.0,
            tick_alpha: 1.0,
        };
        let draw = |renderer: &mut VoxelRenderer, world: &mut World, offset: Vec3| {
            let camera = Camera {
                position: world.center() + offset,
                forward: -Vec3::Y,
                up: Vec3::Z,
                fov_y: 70f32.to_radians(),
            };
            renderer.sync(&gpu.device, &gpu.queue, world);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(
                &gpu.device,
                &gpu.queue,
                &mut encoder,
                &target,
                (128, 128),
                &camera,
                &scene,
            );
            gpu.queue.submit([encoder.finish()]);
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        // Newly exposed holes between resident regions must not acquire a coarse surface.
        // Move across toroidal slab boundaries without waiting for streaming to finish.
        for x in [0.0, 4.0, -4.0, 8.0] {
            let pixels = draw(&mut renderer, &mut world, Vec3::new(x, 100.0, 0.0));
            for y in 56..72 {
                for x in 56..72 {
                    let p = &pixels[(y * 128 + x) * 4..][..4];
                    assert!(p[1] > p[2], "near terrain became far field: {p:?}");
                }
            }
        }
        // Simulation can load every surface region; that must not force orbital LOD0.
        for i in 0..world.chunk_count() {
            world.materialize(i);
        }
        let pixels = draw(&mut renderer, &mut world, Vec3::new(0.0, 300.0, 0.0));
        let p = &pixels[(64 * 128 + 64) * 4..][..4];
        assert!(
            p[2] > p[1],
            "distant resident terrain used exact voxels: {p:?}"
        );
        // Camera inside connected voxels: neither the containing voxel nor internal
        // solid/solid faces may obscure the sky. A wall beyond an air gap must remain.
        let eye = Vec3::new(180.5, 16.5, 0.5);
        let cell = (world.center() + eye).floor().as_ivec3();
        let rock = world.materials().require("basalt").unwrap();
        for depth in 0..3 { world.set(cell - IVec3::Y * depth, rock); }
        let pixels = draw(&mut renderer, &mut world, eye);
        let p = &pixels[(64 * 128 + 64) * 4..][..4];
        assert!(p[0] > p[1] && p[0] > p[2], "initial solid volume obscured sky: {p:?}");
        world.set(cell - IVec3::Y * 5, rock);
        let pixels = draw(&mut renderer, &mut world, eye);
        let p = &pixels[(64 * 128 + 64) * 4..][..4];
        assert!(p[1] > p[0] && p[1] > p[2], "wall after air gap was skipped: {p:?}");
        for offset in 0..2 {
            let index = world.chunk_index((cell >> 5) - IVec3::Y * offset).unwrap();
            world.put_chunk(index, vi_world::Chunk::Uniform(rock));
            world.mark_dirty(index, u64::MAX);
        }
        let pixels = draw(&mut renderer, &mut world, eye);
        let p = &pixels[(64 * 128 + 64) * 4..][..4];
        assert!(p[0] > p[1] && p[0] > p[2], "uniform solid volume obscured sky: {p:?}");


    }

    #[test]
    fn rock_and_loose_ground_share_surface_lighting_but_buildings_keep_flat_faces() {
        let materials = vi_world::test_util::load_materials();
        for name in [
            "regolith",
            "basalt",
            "anorthosite",
            "breccia_rubble",
            "iron_nickel",
        ] {
            assert_eq!(
                material_render_flag(materials.get(materials.require(name).unwrap())),
                -1.0,
                "{name}"
            );
        }
        for (name, expected) in [("machine_frame", 0.0), ("machine_hull", 2.0), ("glow", 1.0)] {
            assert_eq!(
                material_render_flag(materials.get(materials.require(name).unwrap())),
                expected,
                "{name}"
            );
        }
    }

    fn box_at(center: Vec3, half: Vec3) -> ObjectInstance {
        ObjectInstance {
            center: center.to_array(),
            block: 0.0,
            half_extents: half.to_array(),
            material: 7,
            rotation: Quat::IDENTITY.to_array(),
        }
    }

    #[test]
    fn object_culling_keeps_intersections_and_skips_camera_inside() {
        let projection = Mat4::perspective_infinite_reverse_rh(90f32.to_radians(), 1.0, NEAR);
        let objects = [
            box_at(Vec3::new(0.0, 0.0, -5.0), Vec3::ONE),
            box_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ONE),
            box_at(Vec3::new(20.0, 0.0, -5.0), Vec3::ONE),
            box_at(Vec3::new(6.0, 0.0, -5.0), Vec3::splat(2.0)),
            box_at(Vec3::ZERO, Vec3::ONE),
        ];
        let (visible, outside) = visible_objects(&objects, Vec3::ZERO, projection);
        assert_eq!(outside, 2, "keep the box crossing the side plane");
        assert_eq!(visible.len(), 2);
        assert_eq!(visible[0].center, objects[0].center, "nearer boxes first");
        assert!(visible.iter().all(|o| o.center != objects[4].center), "camera-containing box must not be rendered");
        assert!(visible.iter().all(|o| o.material & 255 == 7));
    }

    #[test]
    fn object_culling_skips_rotated_containing_boxes_but_keeps_near_intersections() {
        let projection = Mat4::perspective_infinite_reverse_rh(90f32.to_radians(), 1.0, NEAR);
        let mut enclosing = box_at(Vec3::ZERO, Vec3::new(2.0, 1.0, 0.5));
        enclosing.rotation = Quat::from_rotation_y(0.7).to_array();
        let (visible, _) = visible_objects(&[enclosing], Vec3::new(0.1, 0.0, 0.0), projection);
        assert!(visible.is_empty());
        let near = box_at(Vec3::new(0.0, 0.0, -1.0 - NEAR * 0.5), Vec3::ONE);
        let (visible, outside) = visible_objects(&[near], Vec3::ZERO, projection);
        assert_eq!(visible.len(), 1, "an outside camera must still see the box");
        assert_eq!(outside, 0, "near-plane intersection uses the full-box fallback");
    }

    #[test]
    fn object_face_selection_uses_rotated_local_camera_and_relative_coordinates() {
        let position = Vec3::splat(1_000_000.0);
        let mut object = box_at(position + Vec3::new(0.0, 0.0, -10.0), Vec3::splat(0.5));
        object.rotation = Quat::from_rotation_y(90f32.to_radians()).to_array();
        let projection = Mat4::perspective_infinite_reverse_rh(90f32.to_radians(), 1.0, NEAR);
        let (visible, outside) = visible_objects(&[object], position, projection);
        assert_eq!(outside, 1);
        assert_eq!(visible[0].material & 255, 7);
        assert_eq!(
            visible[0].material >> 8 & 1,
            0,
            "camera is on the local negative X side"
        );
    }

    #[test]
    #[ignore = "requires a native GPU; run explicitly after visibility feedback changes"]
    fn visibility_feedback_keeps_regions_with_equal_low_address_bits() {
        let gpu =
            pollster::block_on(crate::Gpu::new(crate::Gpu::default_instance(), None)).unwrap();
        let source = format!(
            "const BUILDING_GRID_INV: f32 = 0.05;\n{}\n{}",
            include_str!("shaders/common.wgsl"),
            r#"
            @compute @workgroup_size(64)
            fn probe(@builtin(global_invocation_id) tid: vec3u) {
                if (tid.x >= 96u) { return; }
                let i = 43u + tid.x * 65536u;
                let n = frame.dims.x;
                let c = vec3u(i % n, i / n % n, i / (n * n));
                request_detail(vec3i(c * 32u + 16u), 1.0);
            }"#
        );
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("feedback regression"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("feedback regression"),
                layout: None,
                module: &module,
                entry_point: Some("probe"),
                compilation_options: Default::default(),
                cache: None,
            });
        let mut frame = FrameUniforms::zeroed();
        frame.dims = [960, 0, 0, 120];
        let uniforms = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test frame"),
            size: std::mem::size_of_val(&frame) as u64,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: true,
        });
        uniforms
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::bytes_of(&frame));
        uniforms.unmap();
        let feedback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test feedback"),
            size: FEEDBACK_WORDS as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test feedback readback"),
            size: feedback.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: feedback.as_entire_binding(),
                },
            ],
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(2, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&feedback, 0, &readback, 0, feedback.size());
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).unwrap();
        });
        gpu.device.poll(wgpu::PollType::Wait).unwrap();
        rx.recv().unwrap().unwrap();
        let data = readback.slice(..).get_mapped_range();
        let found: std::collections::HashSet<u32> = bytemuck::cast_slice::<u8, u32>(&data)
            .iter()
            .copied()
            .filter(|&id| id != 0)
            .collect();
        assert_eq!(
            found.len(),
            96,
            "visible regions must not alias every 65536 addresses"
        );
        for i in 0..96 {
            assert!(found.contains(&(44 + i * 65536)));
        }
    }

    #[test]
    #[ignore = "requires a native GPU; checks deterministic shadows and live updates without screen resets"]
    fn samples_accumulate_without_screen_resets_or_dither() {
        let gpu = pollster::block_on(crate::Gpu::new(
            crate::GraphicsBackend::Vulkan.instance(), None,
        )).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let rock = world.materials().require("anorthosite").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 2.0))
            .floor()
            .as_ivec3();
        for y in 0..24 {
            for x in 0..5 {
                for z in 0..5 {
                    world.set(base + IVec3::new(x, y, z), rock);
                }
            }
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sample accumulation regression"),
            size: wgpu::Extent3d { width: 192, height: 192, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new(
            &gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world,
        );
        renderer.sync(&gpu.device, &gpu.queue, &mut world);
        renderer.progressive = PROGRESSIVE_SAMPLES;
        let scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::new(0.7, 0.45, 0.3).normalize(),
            sun_intensity: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02, earth_rotation: 0.0,
            highlight: None,
            preview: None,
            show_flagged_chunks: false,
            time: 0.0,
            tick_alpha: 1.0,
        };
        let centre = base.as_vec3() + Vec3::new(2.5, 6.0, 2.5);
        let position = centre + Vec3::new(-30.0, 14.0, -30.0);
        let camera = Camera {
            position,
            forward: (centre - position).normalize(),
            up: Vec3::Y,
            fov_y: 60f32.to_radians(),
        };
        let draw = |renderer: &mut VoxelRenderer, world: &mut World, camera: &Camera| {
            renderer.wait_for_active_pipelines(&gpu.device);
            renderer.sync(&gpu.device, &gpu.queue, world);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (192, 192), camera, &scene);
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::Wait).unwrap();
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        let diff = |a: &[u8], b: &[u8]| {
            a.iter().zip(b).map(|(x, y)| (*x as f32 - *y as f32).abs()).sum::<f32>() / a.len() as f32
        };
        for smooth in [false, true] {
            renderer.smooth_voxels = smooth;
            // Settle detail streaming before measuring temporal stability.
            for _ in 0..64 { draw(&mut renderer, &mut world, &camera); }
            renderer.shadows = ShadowMode::Off;
            draw(&mut renderer, &mut world, &camera);
            renderer.shadows = ShadowMode::Hard;
            let mut previous = draw(&mut renderer, &mut world, &camera);
            let first = previous.clone();
            let mut early = 0.0;
            let mut late = 0.0;
            for frame in 1..=128 {
                let image = draw(&mut renderer, &mut world, &camera);
                let change = diff(&previous, &image);
                if frame <= 3 { early += change / 3.0; }
                if frame > 125 { late += change / 3.0; }
                assert!(!renderer.last_samples_seeded, "Samples must never reseed sparse screen colour");
                previous = image;
            }
            println!("Samples Smooth={smooth} shadow noise: first frames {early:.4}, converged {late:.4}");
            assert!(early < 0.005 && late < 0.005, "hard shadows must be stable immediately: {early} -> {late}");
            let mut maximum_change = 0.0_f32;
            let mut sweeps = renderer.samples_stats().completed_sweeps;
            for frame in 0..48 {
                // A live simulation updates flights each tick, even while the camera is idle.
                world.set_flights(Vec::new());
                world.fly(base + IVec3::new(60, -10, 60), base + IVec3::new(61, -10, 60), rock, 1);
                let mut jitter = camera;
                jitter.position.x += (frame % 2) as f32 * 0.00001;
                let image = draw(&mut renderer, &mut world, &jitter);
                maximum_change = maximum_change.max(diff(&previous, &image));
                assert!(!renderer.last_samples_seeded, "moving voxels reset the whole screen");
                assert_eq!(renderer.samples_stats().completed_sweeps, sweeps + 1);
                sweeps += 1;
                previous = image;
            }
            println!("Samples Smooth={smooth} with live flights and idle camera jitter: maximum frame difference {maximum_change:.4}/255");
            assert!(maximum_change < 2.55, "lighting flashes while the camera is stationary");
            let mut moved = camera;
            let mut motion_change = 0.0_f32;
            for frame in 1..=32 {
                moved.forward = glam::Quat::from_rotation_y(frame as f32 * 0.0006) * camera.forward;
                let image = draw(&mut renderer, &mut world, &moved);
                motion_change = motion_change.max(diff(&previous, &image));
                previous = image;
            }
            for _ in 0..16 {
                let image = draw(&mut renderer, &mut world, &moved);
                motion_change = motion_change.max(diff(&previous, &image));
                previous = image;
            }
            println!("Samples Smooth={smooth} slow camera movement and stop: maximum frame difference {motion_change:.4}/255");
            assert!(motion_change < 2.55, "camera movement or stopping flashes the whole image");
            if let Ok(dir) = std::env::var("VI_SAMPLES_CAPTURE") {
                let dir = std::path::PathBuf::from(dir);
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(dir.join(format!("smooth{}-first-192x192.rgba", smooth as u8)), first).unwrap();
                std::fs::write(dir.join(format!("smooth{}-live-flights-192x192.rgba", smooth as u8)), previous).unwrap();
            }
        }

    }

    #[test]
    #[ignore = "requires a native GPU; checks thin surfaces, flight visibility and smooth shadows"]
    fn smooth_preserves_thin_structures_flights_and_matching_shadows() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let rock = world.materials().require("anorthosite").unwrap();
        let metal = world.materials().require("rocket_blue").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 32.0))
            .floor().as_ivec3();
        // One-voxel-thick deck: the terrain's four-voxel blur must not erase it.
        for z in -3..=3 {
            for x in -3..=3 { world.set(base + IVec3::new(x, 0, z), metal); }
        }
        // An isolated terrain grain disappears from the surface and must also stop casting a shadow.
        world.set(base + IVec3::X * 12, rock);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth surfaces regression"),
            size: wgpu::Extent3d { width: 128, height: 128, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world, gpu.pipeline_cache.clone());
        renderer.smooth_voxels = true;
        renderer.shadows = ShadowMode::Hard;
        let camera = Camera {
            position: base.as_vec3() + Vec3::new(0.5, 12.0, 0.5),
            forward: -Vec3::Y, up: Vec3::Z, fov_y: 55f32.to_radians(),
        };
        let scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::Y, sun_intensity: 1.0, sun_visibility: 0.0,
            earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, highlight: None, preview: None,
            show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5,
        };
        let draw = |renderer: &mut VoxelRenderer, world: &mut World| {
            renderer.wait_for_active_pipelines(&gpu.device);
            for _ in 0..32 {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (128, 128), &camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::Wait).unwrap();
            }
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        let mut results = Vec::new();
        for mode in [1, PROGRESSIVE_SAMPLES, 2, 4] {
            renderer.progressive = mode;
            world.set_flights(Vec::new());
            let deck = draw(&mut renderer, &mut world);
            let blue = deck.chunks_exact(4).filter(|p| p[2] > p[0].saturating_add(30) && p[2] > p[1].saturating_add(30)).count();
            world.fly(base + IVec3::new(0, 5, 0), base + IVec3::new(0, 3, 0), rock, 4);
            let flight = draw(&mut renderer, &mut world);
            let changed = deck.chunks_exact(4).zip(flight.chunks_exact(4))
                .filter(|(a, b)| a.iter().zip(b.iter()).take(3).any(|(a, b)| a.abs_diff(*b) > 20)).count();
            // The flight retains its voxel silhouette even when terrain smoothing is enabled.
            let corner = (55 * 128 + 55) * 4;
            let cube_corner = deck[corner..corner + 3].iter().zip(&flight[corner..corner + 3])
                .any(|(a, b)| a.abs_diff(*b) > 3);
            world.set_flights(Vec::new());
            world.fly(base + IVec3::new(0, -3, 0), base + IVec3::new(0, -5, 0), rock, 4);
            let occluded = draw(&mut renderer, &mut world);
            let occlusion_error = deck.iter().zip(&occluded).map(|(a, b)| a.abs_diff(*b) as u64).sum::<u64>() as f64 / deck.len() as f64;
            world.set_flights(Vec::new());
            let landed = draw(&mut renderer, &mut world);
            let restored = deck.iter().zip(&landed).map(|(a, b)| a.abs_diff(*b) as u64).sum::<u64>() as f64 / deck.len() as f64;
            println!("mode {mode}: thin deck {blue} pixels, flying grain {changed} pixels, cube silhouette {cube_corner}, occluded flight difference {occlusion_error:.4}, removed flight difference {restored:.4}");
            results.push((mode, blue, changed, cube_corner, occlusion_error, restored));
        }
        // Probe the actual shadow function shared by terrain, objects and particles.
        // Left: a filtered-out grain. Right: the independently smoothed metal deck.
        let source = format!(
            "const BUILDING_GRID_INV: f32 = 0.1;\n{}\n@fragment fn fs_probe(in: FullscreenOut) -> @location(0) vec4f {{\n\
             let base = vec3f({}.0, {}.0, {}.0);\n\
             let p = base + select(vec3f(0.5, -2.0, 0.5), vec3f(12.5, -2.0, 0.5), in.pos.x < 64.0);\n\
             return vec4f(vec3f(sun_shadow(p, 1.0)), 1.0); }}",
            include_str!("shaders/common.wgsl"), base.x, base.y, base.z,
        );
        let shader = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("smooth shadow regression"), source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("smooth shadow regression"), layout: Some(&renderer.scene_pipeline_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_fullscreen"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs_probe"),
                targets: &[Some(wgpu::ColorTargetState { format: texture.format(), blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default() }),
            primitive: Default::default(), depth_stencil: None, multisample: Default::default(), multiview: None, cache: None,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("smooth shadow probe"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &target, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &renderer.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        let shadows = crate::read_texture_rgba8(&gpu, &texture).unwrap();
        let grain_lit = shadows[(64 * 128 + 32) * 4];
        let deck_lit = shadows[(64 * 128 + 96) * 4];
        println!("smooth shadows: removed terrain grain sunlight {grain_lit}/255, thin deck sunlight {deck_lit}/255");
        for (mode, blue, changed, cube_corner, occlusion_error, restored) in results {
            assert!(blue > 512, "mode {mode}: thin structure disappeared ({blue} pixels)");
            assert!(changed > 16, "mode {mode}: flying grain disappeared ({changed} pixels)");
            assert!(cube_corner, "mode {mode}: flight lost its cube silhouette");
            assert!(occlusion_error < 0.5, "mode {mode}: buried flight rendered through the deck ({occlusion_error})");
            assert!(restored < 0.5, "mode {mode}: flight left stale history ({restored})");
        }
        assert_eq!(grain_lit, 255, "invisible terrain grain still casts a voxel shadow");
        assert_eq!(deck_lit, 0, "thin smoothed deck lost its shadow");
    }

    #[test]
    #[ignore = "requires a native GPU; switches actual shader variants in every rendering mode"]
    fn smooth_changes_geometry_in_every_mode_and_switches_back() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let rock = world.materials().require("anorthosite").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 6.0)).floor().as_ivec3();
        // Isolated grains and a stair edge must change silhouette in Smooth mode.
        for y in 0..12 {
            for x in 0..6 {
                for z in 0..6 {
                    if x + z > y / 2 { world.set(base + IVec3::new(x, y, z), rock); }
                }
            }
        }
        for x in 0..5 { world.set(base + IVec3::new(x * 3 - 4, 15, 0), rock); }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth mode regression"),
            size: wgpu::Extent3d { width: 127, height: 129, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let construction = std::time::Instant::now();
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world, gpu.pipeline_cache.clone());
        println!("initial voxel renderer construction: {:.2}s", construction.elapsed().as_secs_f32());
        renderer.shadows = ShadowMode::Off;
        let aim = base.as_vec3() + Vec3::new(2.5, 7.0, 2.5);
        let position = aim + Vec3::new(-18.0, 8.0, -22.0);
        let camera = Camera { position, forward: (aim - position).normalize(), up: Vec3::Y, fov_y: 55f32.to_radians() };
        let scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::new(-0.3, 1.0, -0.4).normalize(), sun_intensity: 1.0,
            sun_visibility: 0.0, earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, highlight: None,
            preview: None, show_flagged_chunks: false, time: 0.0, tick_alpha: 1.0,
        };
        let mut object = box_at(aim + Vec3::new(-5.0, 2.0, -3.0), Vec3::splat(2.0));
        object.material = world.materials().require("rocket_blue").unwrap() as u32;
        renderer.set_objects(&gpu.device, &gpu.queue, &[object]);
        let mut samples_reference: Option<Vec<u8>> = None;
        for mode in [PROGRESSIVE_SAMPLES, 1, 2, 4] {
            renderer.progressive = mode;
            let mut images = Vec::new();
            for smooth in [false, true, false] {
                renderer.smooth_voxels = smooth;
                renderer.wait_for_active_pipelines(&gpu.device);
                for _ in 0..96 {
                    renderer.sync(&gpu.device, &gpu.queue, &mut world);
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (127, 129), &camera, &scene);
                    gpu.queue.submit([encoder.finish()]);
                    gpu.device.poll(wgpu::PollType::Wait).unwrap();
                }
                let image = crate::read_texture_rgba8(&gpu, &texture).unwrap();
                assert!(image.chunks_exact(4).any(|p| p[0] > 20 || p[1] > 20 || p[2] > 20), "mode {mode}: black frame");
                images.push(image);
            }
            if mode == PROGRESSIVE_SAMPLES { samples_reference = Some(images[1].clone()); }
            if mode == 1 {
                let reference = samples_reference.as_ref().unwrap();
                let error = reference.iter().zip(&images[1]).map(|(a, b)| a.abs_diff(*b) as u64).sum::<u64>() as f64 / reference.len() as f64;
                println!("converged Samples versus full scene (including buildings, odd resolution): mean difference {error:.4}");
                assert!(error < 0.5, "converged scene samples differ from the full renderer: {error}");
            }
            let changed = images[0].chunks_exact(4).zip(images[1].chunks_exact(4))
                .filter(|(a, b)| a.iter().zip(b.iter()).take(3).any(|(a, b)| a.abs_diff(*b) > 8)).count();
            let restored = images[0].iter().zip(&images[2]).map(|(a, b)| a.abs_diff(*b) as u64).sum::<u64>() as f64 / images[0].len() as f64;
            println!("mode {mode}: Smooth changed {changed} pixels, switch back difference {restored:.4}");
            assert!(changed > 64, "mode {mode}: Smooth did not change the rendered geometry");
            assert!(restored < 0.5, "mode {mode}: switching Smooth off did not restore the voxel variant");
        }
        // The first Samples frame must show each exact primary pixel. Comparing the
        // ray-cost image removes lighting differences and detects any neighbour stretching.
        renderer.ray_cost = true;
        let draw_once = |renderer: &mut VoxelRenderer| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (127, 129), &camera, &scene);
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::Wait).unwrap();
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        for smooth in [false, true] {
            renderer.smooth_voxels = smooth;
            renderer.progressive = 1;
            renderer.wait_for_active_pipelines(&gpu.device);
            let full = draw_once(&mut renderer);
            renderer.progressive = PROGRESSIVE_SAMPLES;
            renderer.sample_budget = SampleBudget::new(&gpu.device, TIMESTAMPS);
            renderer.wait_for_active_pipelines(&gpu.device);
            let first = draw_once(&mut renderer);
            assert_eq!(renderer.samples_stats().rays, 127 * 129, "Samples must cover the entire lighting image");
            let error = full.iter().zip(&first).map(|(a, b)| a.abs_diff(*b) as u64).sum::<u64>() as f64 / full.len() as f64;
            println!("first Samples frame, Smooth={smooth}: full-resolution primary image difference {error:.6}");
            assert!(error < 0.01, "a sparse batch stretched or lost full-resolution pixels: {error}");
        }
        let sweeps = renderer.samples_stats().completed_sweeps;
        draw_once(&mut renderer);
        assert_eq!(renderer.samples_stats().completed_sweeps, sweeps + 1);
        assert!(!renderer.last_samples_seeded, "camera jitter must not restart the image");

    }

    #[test]
    #[ignore = "requires a native GPU; checks helmet compositing and visibility"]
    fn helmet_preserves_the_view_and_disappears_when_disabled() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(32);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("helmet regression"),
            size: wgpu::Extent3d { width: 320, height: 180, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, texture.format(), &world, gpu.pipeline_cache.clone());
        renderer.progressive = 1;
        renderer.world_visible = false;
        renderer.fog_density = 0.0;
        let camera = Camera { position: world.center() + Vec3::Y * 80.0, forward: Vec3::Z, up: Vec3::Y, fov_y: 70f32.to_radians() };
        let mut scene = SceneParams {
            helmet_visible: false, flashlight: false, sun_dir: Vec3::Y, sun_intensity: 1.0, sun_visibility: 0.0,
            earth_dir: -Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, highlight: None, preview: None,
            show_flagged_chunks: false, time: 0.0, tick_alpha: 0.0,
        };
        let draw = |renderer: &mut VoxelRenderer, scene: &SceneParams| {
            renderer.wait_for_active_pipelines(&gpu.device);
            renderer.sync(&gpu.device, &gpu.queue, &mut world);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (320, 180), &camera, scene);
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::Wait).unwrap();
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        let mut draw = draw;
        let clear = draw(&mut renderer, &scene);
        scene.helmet_visible = true;
        let helmet = draw(&mut renderer, &scene);
        let pixel = |image: &[u8], x: usize, y: usize| image[(y * 320 + x) * 4..(y * 320 + x) * 4 + 3].to_vec();
        for y in [0, 179] {
            assert!(pixel(&helmet, 160, y).iter().all(|&c| c > 180), "white shell missing at y={y}");
        }
        assert!(pixel(&helmet, 160, 90).iter().zip(pixel(&clear, 160, 90)).all(|(&a, b)| a.abs_diff(b) < 12), "glass obscures the centre");
        renderer.render_scale = 0.5;
        let scaled = draw(&mut renderer, &scene);
        for y in [0, 179] { assert_eq!(pixel(&helmet, 160, y), pixel(&scaled, 160, y)); }
        renderer.render_scale = 1.0;
        scene.helmet_visible = false;
        assert_eq!(clear, draw(&mut renderer, &scene), "helmet left a trace after being hidden");
    }

    /// Exact frames of every deterministic mode for shader refactors: run once with
    /// `VI_SHADER_REFERENCE_WRITE=1` before a change, then without it to compare byte for byte.
    /// Budgeted Samples is left out: its batch sizes follow GPU timing.
    #[test]
    #[ignore = "requires a native GPU and VI_SHADER_REFERENCE=<directory>"]
    fn shader_reference_images() {
        let dir = std::path::PathBuf::from(std::env::var("VI_SHADER_REFERENCE").expect("VI_SHADER_REFERENCE directory"));
        let write = std::env::var_os("VI_SHADER_REFERENCE_WRITE").is_some();
        std::fs::create_dir_all(&dir).unwrap();
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let rock = world.materials().require("anorthosite").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 6.0)).floor().as_ivec3();
        for y in 0..12 {
            for x in 0..6 {
                for z in 0..6 {
                    if x + z > y / 2 { world.set(base + IVec3::new(x, y, z), rock); }
                }
            }
        }
        for x in 0..5 { world.set(base + IVec3::new(x * 3 - 4, 15, 0), rock); }
        let (width, height) = (161, 121);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shader reference"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world, gpu.pipeline_cache.clone());
        let aim = base.as_vec3() + Vec3::new(2.5, 7.0, 2.5);
        let position = aim + Vec3::new(-18.0, 8.0, -22.0);
        let camera = Camera { position, forward: (aim - position).normalize(), up: Vec3::Y, fov_y: 55f32.to_radians() };
        let scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::new(-0.5, 0.7, 0.4).normalize(), sun_intensity: 1.0,
            sun_visibility: 0.0, earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, highlight: None,
            preview: None, show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5,
        };
        let mut object = box_at(aim + Vec3::new(-5.0, 2.0, -3.0), Vec3::splat(2.0));
        object.material = world.materials().require("rocket_blue").unwrap() as u32;
        renderer.set_objects(&gpu.device, &gpu.queue, &[object]);
        world.fly(base + IVec3::new(-3, 14, 2), base + IVec3::new(-3, 12, 2), rock, u16::MAX);
        let draw = |renderer: &mut VoxelRenderer, world: &mut World, frames: u32| {
            renderer.wait_for_active_pipelines(&gpu.device);
            for _ in 0..frames {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (width, height), &camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::Wait).unwrap();
            }
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        renderer.progressive = 1;
        draw(&mut renderer, &mut world, 96);
        let mut failures = Vec::new();
        let mut compare = |name: String, image: Vec<u8>| {
            let path = dir.join(format!("{name}.rgba"));
            if write {
                std::fs::write(&path, &image).unwrap();
                return;
            }
            let reference = std::fs::read(&path).unwrap_or_else(|_| panic!("missing reference {}", path.display()));
            let differing = reference.iter().zip(&image).filter(|(a, b)| a != b).count();
            let largest = reference.iter().zip(&image).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
            println!("{name}: {differing} differing bytes, largest difference {largest}");
            if differing > 0 { failures.push(name); }
        };
        for smooth in [false, true] {
            for (label, progressive, split) in [("full", 1, false), ("2x2", 2, false), ("4x4", 4, false), ("split", PROGRESSIVE_SAMPLES, true)] {
                for shadows in [ShadowMode::Hard, ShadowMode::Off] {
                    renderer.smooth_voxels = smooth;
                    renderer.progressive = progressive;
                    renderer.samples_split_lighting = split;
                    renderer.shadows = shadows;
                    let image = draw(&mut renderer, &mut world, 48);
                    compare(format!("{label}-smooth{}-{shadows:?}", smooth as u8), image);
                }
            }
            renderer.progressive = 1;
            renderer.samples_split_lighting = false;
            renderer.shadows = ShadowMode::Hard;
            renderer.ray_cost = true;
            let image = draw(&mut renderer, &mut world, 4);
            compare(format!("raycost-smooth{}", smooth as u8), image);
            renderer.ray_cost = false;
        }
        // Hybrid near raster: voxel mode only.
        renderer.smooth_voxels = false;
        renderer.raster_near = 128.0;
        for shadows in [ShadowMode::Hard, ShadowMode::Off] {
            renderer.shadows = shadows;
            let image = draw(&mut renderer, &mut world, 20);
            compare(format!("hybrid-{shadows:?}"), image);
        }
        // Edited tiles of 2x2/4x4 history are traced at full resolution in the same frame.
        renderer.raster_near = 0.0;
        renderer.shadows = ShadowMode::Hard;
        for smooth in [false, true] {
            for progressive in [2, 4] {
                renderer.smooth_voxels = smooth;
                renderer.progressive = progressive;
                draw(&mut renderer, &mut world, 48);
                let cell = base + IVec3::new(4, 12 + progressive as i32, 4);
                world.set(cell, rock);
                let image = draw(&mut renderer, &mut world, 1);
                compare(format!("edit-{progressive}-smooth{}", smooth as u8), image);
                world.set(cell, 0);
                draw(&mut renderer, &mut world, 1);
            }
        }
        assert!(failures.is_empty(), "frames changed: {failures:?}");
    }

    /// Diagnostic frames of natural terrain from eye height out to the clipmap range, with and
    /// without Smooth; raw RGBA written to `VI_TERRAIN_CAPTURE=<directory>`.
    #[test]
    #[ignore = "requires a native GPU and VI_TERRAIN_CAPTURE=<directory>"]
    fn smooth_terrain_capture() {
        let dir = std::path::PathBuf::from(std::env::var("VI_TERRAIN_CAPTURE").expect("VI_TERRAIN_CAPTURE directory"));
        std::fs::create_dir_all(&dir).unwrap();
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(1024);
        let (width, height) = (960, 540);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth terrain capture"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world, gpu.pipeline_cache.clone());
        renderer.shadows = ShadowMode::Hard;
        let scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::new(-0.6, 0.45, 0.3).normalize(), sun_intensity: 1.0,
            sun_visibility: 0.0, earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, highlight: None,
            preview: None, show_flagged_chunks: false, time: 0.0, tick_alpha: 1.0,
        };
        let up = Vec3::new(0.2, 1.0, 0.1).normalize();
        let ground = world.center() + up * world.generator().surface_radius(up);
        let north = up.cross(Vec3::X).normalize();
        for (name, eye, tilt) in [("eye", 34.0, 0.25), ("high", 200.0, 0.45)] {
            let camera = Camera { position: ground + up * eye, forward: (north - up * tilt).normalize(), up, fov_y: 70f32.to_radians() };
            for smooth in [false, true] {
                renderer.smooth_voxels = smooth;
                renderer.wait_for_active_pipelines(&gpu.device);
                for _ in 0..160 {
                    renderer.sync(&gpu.device, &gpu.queue, &mut world);
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (width, height), &camera, &scene);
                    gpu.queue.submit([encoder.finish()]);
                    gpu.device.poll(wgpu::PollType::Wait).unwrap();
                }
                let image = crate::read_texture_rgba8(&gpu, &texture).unwrap();
                std::fs::write(dir.join(format!("{name}-smooth{}-{width}x{height}.rgba", smooth as u8)), image).unwrap();
                renderer.ray_cost = true;
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (width, height), &camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::Wait).unwrap();
                let diagnostic = crate::read_texture_rgba8(&gpu, &texture).unwrap();
                // The sky is connected to the image boundary. Red components enclosed by
                // terrain are missed surfaces, not the valid silhouette of this solid moon.
                let red: Vec<bool> = diagnostic.chunks_exact(4)
                    .map(|p| u32::from(p[0]) * 5 > u32::from(p[1]) * 7
                        && u32::from(p[0]) * 5 > u32::from(p[2]) * 7).collect();
                let mut exterior = vec![false; red.len()];
                let mut queue = std::collections::VecDeque::new();
                for y in 0..height as usize { for x in 0..width as usize {
                    let i = y * width as usize + x;
                    if (x == 0 || y == 0 || x + 1 == width as usize || y + 1 == height as usize) && red[i] {
                        exterior[i] = true;
                        queue.push_back((x, y));
                    }
                } }
                while let Some((x, y)) = queue.pop_front() {
                    for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 { continue; }
                        let i = ny as usize * width as usize + nx as usize;
                        if red[i] && !exterior[i] { exterior[i] = true; queue.push_back((nx as usize, ny as usize)); }
                    }
                }
                let holes = red.iter().zip(exterior).filter(|(red, exterior)| **red && !exterior).count();
                println!("{name}, Smooth {smooth}: {holes} interior missed pixels");
                std::fs::write(dir.join(format!("{name}-rays-smooth{}-{width}x{height}.rgba", smooth as u8)), diagnostic).unwrap();
                assert_eq!(holes, 0, "Smooth must not leave gaps inside natural terrain");
                renderer.ray_cost = false;
            }
        }
    }

    /// Diagnostic frames of building blocks standing on regolith, one with a boulder against
    /// its wall, with and without Smooth; raw RGBA written to `VI_JOIN_CAPTURE=<directory>`.
    #[test]
    #[ignore = "requires a native GPU and VI_JOIN_CAPTURE=<directory>"]
    fn smooth_join_capture() {
        let dir = std::path::PathBuf::from(std::env::var("VI_JOIN_CAPTURE").expect("VI_JOIN_CAPTURE directory"));
        std::fs::create_dir_all(&dir).unwrap();
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let materials = world.materials();
        let (regolith, rock, hull, block) = (
            materials.require("regolith").unwrap(), materials.require("anorthosite").unwrap(),
            materials.require("machine_hull").unwrap(), materials.require("launch_pad").unwrap(),
        );
        let base = (world.center() + Vec3::Y * world.generator().surface_radius(Vec3::Y)).floor().as_ivec3();
        // Buildings: hull cells min..max (exclusive) above a flat regolith slab.
        let buildings = [(IVec3::new(-10, 1, -6), IVec3::new(0, 7, 4)), (IVec3::new(4, 1, -12), IVec3::new(10, 4, -4))];
        for x in -26..=26 {
            for z in -26..=26 {
                for y in -6..=12 {
                    let local = IVec3::new(x, y, z);
                    let inside = buildings.iter().any(|(lo, hi)| local.cmpge(*lo).all() && local.cmplt(*hi).all());
                    let material = if y <= 0 {
                        regolith
                    } else if inside {
                        hull
                    } else if (local - IVec3::new(1, 2, -1)).length_squared() <= 6 {
                        rock
                    } else {
                        0
                    };
                    world.set(base + local, material);
                }
            }
        }
        let objects: Vec<ObjectInstance> = buildings.iter().map(|(lo, hi)| {
            let mut object = box_at(base.as_vec3() + (*lo + *hi).as_vec3() * 0.5, (*hi - *lo).as_vec3() * 0.5);
            object.material = block as u32;
            object
        }).collect();
        let (width, height) = (800, 450);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("smooth join capture"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world, gpu.pipeline_cache.clone());
        renderer.shadows = ShadowMode::Hard;
        renderer.set_objects(&gpu.device, &gpu.queue, &objects);
        let scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::new(-0.5, 0.7, 0.4).normalize(), sun_intensity: 1.0,
            sun_visibility: 0.0, earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, highlight: None,
            preview: None, show_flagged_chunks: false, time: 0.0, tick_alpha: 1.0,
        };
        let aim = base.as_vec3() + Vec3::new(-1.0, 2.0, -3.0);
        for (name, offset) in [("near", Vec3::new(-14.0, 7.0, -16.0)), ("edge", Vec3::new(-30.0, 6.0, 6.0))] {
            let position = aim + offset;
            let camera = Camera { position, forward: (aim - position).normalize(), up: Vec3::Y, fov_y: 60f32.to_radians() };
            for smooth in [false, true] {
                renderer.smooth_voxels = smooth;
                renderer.wait_for_active_pipelines(&gpu.device);
                for _ in 0..48 {
                    renderer.sync(&gpu.device, &gpu.queue, &mut world);
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (width, height), &camera, &scene);
                    gpu.queue.submit([encoder.finish()]);
                    gpu.device.poll(wgpu::PollType::Wait).unwrap();
                }
                let image = crate::read_texture_rgba8(&gpu, &texture).unwrap();
                std::fs::write(dir.join(format!("{name}-smooth{}-{width}x{height}.rgba", smooth as u8)), image).unwrap();
            }
        }
    }

    #[test]
    #[ignore = "requires a native GPU; compares split-lighting surface buffers with the full renderer"]
    fn split_lighting_surfaces_match_the_full_scene() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let rock = world.materials().require("anorthosite").unwrap();
        let base = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 6.0)).floor().as_ivec3();
        // A stair block casts sun shadows on the ground and on itself.
        for y in 0..12 {
            for x in 0..6 {
                for z in 0..6 {
                    if x + z > y / 2 { world.set(base + IVec3::new(x, y, z), rock); }
                }
            }
        }
        let (width, height) = (127, 129);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("split lighting regression"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world, gpu.pipeline_cache.clone());
        let aim = base.as_vec3() + Vec3::new(2.5, 7.0, 2.5);
        let position = aim + Vec3::new(-18.0, 8.0, -22.0);
        let camera = Camera { position, forward: (aim - position).normalize(), up: Vec3::Y, fov_y: 55f32.to_radians() };
        let scene = SceneParams {
            helmet_visible: false, flashlight: false,
            sun_dir: Vec3::new(-0.5, 0.7, 0.4).normalize(), sun_intensity: 1.0,
            sun_visibility: 0.0, earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, highlight: None,
            preview: None, show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5,
        };
        let mut object = box_at(aim + Vec3::new(-5.0, 2.0, -3.0), Vec3::splat(2.0));
        object.material = world.materials().require("rocket_blue").unwrap() as u32;
        renderer.set_objects(&gpu.device, &gpu.queue, &[object]);
        world.fly(base + IVec3::new(-3, 14, 2), base + IVec3::new(-3, 12, 2), rock, u16::MAX);
        let mut draw = |renderer: &mut VoxelRenderer, frames: u32| {
            renderer.wait_for_active_pipelines(&gpu.device);
            for _ in 0..frames {
                renderer.sync(&gpu.device, &gpu.queue, &mut world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (width, height), &camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::Wait).unwrap();
            }
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        let difference = |a: &[u8], b: &[u8]| {
            let mean = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y) as u64).sum::<u64>() as f64 / a.len() as f64;
            let large = a.chunks_exact(4).zip(b.chunks_exact(4))
                .filter(|(p, q)| p.iter().zip(q.iter()).take(3).any(|(x, y)| x.abs_diff(*y) > 8)).count();
            (mean, large)
        };
        // Streaming must settle before the two paths can see the same world.
        renderer.progressive = 1;
        draw(&mut renderer, 96);
        for smooth in [false, true] {
            for shadows in [ShadowMode::Hard, ShadowMode::Off] {
                renderer.smooth_voxels = smooth;
                renderer.shadows = shadows;
                renderer.samples_split_lighting = false;
                renderer.progressive = 1;
                let full = draw(&mut renderer, 8);
                let full_times = renderer.read_pass_times(&gpu.device);
                renderer.samples_split_lighting = true;
                renderer.progressive = PROGRESSIVE_SAMPLES;
                let split = draw(&mut renderer, 2);
                assert!(renderer.split_lighting_ready(), "split lighting pipelines were not prepared");
                let times = renderer.read_pass_times(&gpu.device);
                let (mean, large) = difference(&full, &split);
                println!("split lighting, Smooth={smooth}, {shadows:?}: mean difference {mean:.4}/255, {large} pixels over 8/255; GPU world+objects ms: full {:?}, split {:?}",
                    full_times.map(|t| t.world + t.objects), times.map(|t| t.world));
                assert!(full.chunks_exact(4).any(|p| p[0] > 20 || p[1] > 20 || p[2] > 20), "black reference frame");
                assert!(mean < 0.25 && large < (width * height / 500) as usize,
                    "Smooth={smooth}, {shadows:?}: surface buffers differ from the full renderer ({mean}, {large} pixels)");
            }
        }
    }
}
