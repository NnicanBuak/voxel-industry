use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Mat4, Quat, Vec2, Vec3, Vec4};
use vi_core::{MaterialRegistry, MaterialState};
use vi_world::{World, CHUNK_SIZE};

use crate::clipmaps::{ClipLevel, Clipmaps, CLIP_LEVELS};
use crate::smooth_volume::SmoothVolume;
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
    /// Several sun rays per pixel spread over a cone, dithered between pixels.
    #[default]
    Soft,
    /// One sun ray per pixel.
    Hard,
    /// No sun rays: every surface facing the sun is lit.
    Off,
}

impl ShadowMode {
    /// `frame.params.w` in common.wgsl: 1 soft, 0 hard, -1 off.
    fn softness(self) -> f32 {
        match self {
            Self::Soft => 1.0,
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

/// `VoxelRenderer::progressive` value that accumulates samples at full resolution instead of
/// tracing pixel blocks.
pub const PROGRESSIVE_SAMPLES: u32 = 0;
/// Debug-flag bit telling the shaders that frames are accumulated samples.
const ACCUMULATE_FLAG: u32 = 4;
/// Debug-flag bit for the experimental smooth voxel surfaces (common.wgsl SMOOTH_VOXELS).
const SMOOTH_FLAG: u32 = 8;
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
    /// Placement allowed (green) or blocked (red).
    pub valid: bool,
}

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
    /// Unit vector towards the sun.
    pub sun_dir: Vec3,
    pub sun_intensity: f32,
    /// Fraction of the sun disk visible from the camera (0..1); scales lens glare.
    pub sun_visibility: f32,
    /// Unit vector towards Earth.
    pub earth_dir: Vec3,
    /// Earth angular radius, radians.
    pub earth_radius: f32,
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
    /// Near plane (voxels), internal/output resolution x and y, shadow softness (-1 off, 0 hard, 1 soft).
    params: [f32; 4],
    /// xyz reserved; w shadow reach in world voxels.
    lod_distances: [f32; 4],
    /// Minimum/maximum terrain height, height-map face resolution, surface material.
    terrain: [f32; 4],
    dims: [u32; 4],
    /// x = tick alpha, y = progressive block edge (1 = off), z = block phase, w = view stamp.
    anim: [f32; 4],
    clip_levels: [ClipLevel; CLIP_LEVELS],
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
    pub clipmaps: f32,
    pub world: f32,
    pub objects: f32,
    pub composite: f32,
    /// Near raster pass (0 when disabled).
    pub raster: f32,
    /// Near mesh build of the last frame that rebuilt it.
    pub mesh: f32,
}

/// Timestamp queries around the passes (two per pass).
struct GpuTimer {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Nanoseconds per timestamp tick.
    period: f32,
}

const TIMESTAMPS: u32 = 12;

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
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timer resolve"),
                size,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timer readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            period: queue.get_timestamp_period(),
        })
    }

    fn writes(&self, pass: u32) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(pass * 2),
            end_of_pass_write_index: Some(pass * 2 + 1),
        })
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
    merge_group: wgpu::BindGroup,
    /// Near raster pass output and its reader for the hybrid world pass.
    raster_ids: wgpu::TextureView,
    hybrid_group: wgpu::BindGroup,
}

/// Renders a frame in three passes: the voxel world raymarched into an HDR target with depth,
/// buildings rasterized on top with depth testing, and a composite pass that tone maps and
/// adds display-space effects into the output view.
pub struct VoxelRenderer {
    clipmaps: Clipmaps,
    /// Blurred occupancy near the camera for `smooth_voxels`; idle while that mode is off.
    smooth_volume: SmoothVolume,
    sky_pipeline: wgpu::RenderPipeline,
    world_pipeline: wgpu::RenderPipeline,
    world_progressive_pipeline: wgpu::RenderPipeline,
    /// Progressive mode: traces every pixel of screen tiles covering edited voxels.
    world_direct_pipeline: wgpu::RenderPipeline,
    /// Samples mode: full-resolution trace blended into the history as a running average.
    world_samples_pipeline: wgpu::RenderPipeline,
    world_merge_pipeline: wgpu::RenderPipeline,
    world_fill_pipeline: wgpu::RenderPipeline,
    world_hybrid_pipeline: wgpu::RenderPipeline,
    raster_pipeline: wgpu::RenderPipeline,
    near_raster: NearRaster,
    fill_layout: wgpu::BindGroupLayout,
    object_pipeline: wgpu::RenderPipeline,
    object_inside_pipeline: wgpu::RenderPipeline,
    particle_pipeline: wgpu::RenderPipeline,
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
    objects: Vec<ObjectInstance>,
    objects_dirty: bool,
    object_view: Option<[f32; 19]>,
    feedback_frame: u32,
    targets: Option<Targets>,
    timer: Option<GpuTimer>,
    gpu_world: GpuWorld,
    center: Vec3,
    radius: f32,
    world_visible: bool,
    particles: wgpu::Buffer,
    flight_version: u64,
    /// Whether in-flight voxels are drawn as individual particles.
    flight_render_enabled: bool,
    particle_count: u32,
    /// Internal resolution of the world and object passes relative to the output, 0.25..1.
    /// Raymarching cost scales with pixel count; composite upsamples to the output size.
    pub render_scale: f32,
    /// Progressive world tracing: block edge 2 or 4 traces one pixel per block each frame;
    /// 1 traces every pixel. A still view converges to the full image after edge² frames.
    /// [`PROGRESSIVE_SAMPLES`] traces every pixel each frame with a different shadow sample and
    /// averages them while the view stays still.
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
        let gpu_world = GpuWorld::new(device, queue, world);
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
        let clipmaps = Clipmaps::new(device, &source_layout);
        let smooth_volume = SmoothVolume::new(device, &source_layout);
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
        let world_shader = module(
            "world pass",
            &format!("{}
{}", include_str!("shaders/raster.wgsl"), include_str!("shaders/world.wgsl")),
        );
        let object_shader = module("object pass", include_str!("shaders/objects.wgsl"));
        let particle_shader = module("particle pass", include_str!("shaders/particles.wgsl"));
        let composite_shader = module("composite pass", include_str!("shaders/composite.wgsl"));

        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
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
            cache: None,
        });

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
                entry_point: Some("fs_world"),
                targets: &hdr_target,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_state(wgpu::CompareFunction::Always),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let history_trace_pipeline = |label, entry_point| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_shader,
                entry_point: Some(entry_point),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: HISTORY_AUX_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let world_progressive_pipeline = history_trace_pipeline("progressive world trace", "fs_world_progressive");
        let world_direct_pipeline = history_trace_pipeline("progressive world edits", "fs_world_direct");
        let sample_blend = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Constant,
            dst_factor: wgpu::BlendFactor::OneMinusConstant,
            operation: wgpu::BlendOperation::Add,
        };
        // Same shader as the edit pass; only the colour target blends: new * constant +
        // history * (1 - constant). Depth and stamp replace the history.
        let world_samples_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sample accumulation world trace"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_shader,
                entry_point: Some("fs_world_direct"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(wgpu::BlendState { color: sample_blend, alpha: sample_blend }),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: HISTORY_AUX_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let fill_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("progressive fill layout"),
            bind_group_layouts: &[&layout, &fill_layout],
            push_constant_ranges: &[],
        });
        let world_merge_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("progressive world merge"),
            layout: Some(&fill_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_shader,
                entry_point: Some("fs_world_merge"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: HISTORY_AUX_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let world_fill_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("progressive world fill"),
            layout: Some(&fill_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_shader,
                entry_point: Some("fs_world_fill"),
                targets: &hdr_target,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_state(wgpu::CompareFunction::Always),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let near_raster = NearRaster::new(device, &source_layout, world.materials());
        let hybrid_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hybrid world layout"),
            bind_group_layouts: &[&layout, &near_raster.hybrid_layout],
            push_constant_ranges: &[],
        });
        let world_hybrid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hybrid world pass"),
            layout: Some(&hybrid_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_shader,
                entry_point: Some("fs_world_hybrid"),
                targets: &hdr_target,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_state(wgpu::CompareFunction::Always),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let raster_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("near raster layout"),
            bind_group_layouts: &[&layout, &near_raster.geometry_layout],
            push_constant_ranges: &[],
        });
        let raster_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("near raster pass"),
            layout: Some(&raster_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &world_shader,
                entry_point: Some("vs_raster"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &world_shader,
                entry_point: Some("fs_raster"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: RASTER_ID_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            // vs_raster rejects back faces itself; corner order does not encode the side.
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: depth_state(wgpu::CompareFunction::Greater),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let instance_attributes = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32,
            2 => Float32x3,
            3 => Uint32,
            4 => Float32x4,
        ];
        let object_pipeline = |entry_point, cull_mode| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&scene_layout),
                vertex: wgpu::VertexState {
                    module: &object_shader,
                    entry_point: Some(entry_point),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ObjectInstance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &instance_attributes,
                    }],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &object_shader,
                    entry_point: Some("fs_object"),
                    targets: &hdr_target,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode,
                    ..Default::default()
                },
                // Reversed Z: nearer is larger.
                depth_stencil: depth_state(wgpu::CompareFunction::GreaterEqual),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let object_inside_pipeline = object_pipeline("vs_object_inside", None);
        let object_pipeline = object_pipeline("vs_object", Some(wgpu::Face::Back));

        // Flying voxels are cubes depth-tested against the world and the buildings.
        let particle_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particle pass"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &particle_shader,
                entry_point: Some("vs_particle"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &particle_shader,
                entry_point: Some("fs_particle"),
                targets: &hdr_target,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: depth_state(wgpu::CompareFunction::GreaterEqual),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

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
            cache: None,
        });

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
        Self {
            clipmaps,
            smooth_volume,
            sky_pipeline,
            source_layout,
            source_group,
            world_pipeline,
            world_progressive_pipeline,
            world_direct_pipeline,
            world_samples_pipeline,
            world_merge_pipeline,
            world_fill_pipeline,
            world_hybrid_pipeline,
            raster_pipeline,
            near_raster,
            fill_layout,
            object_pipeline,
            object_inside_pipeline,
            particle_pipeline,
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
            objects: Vec::new(),
            objects_dirty: true,
            object_view: None,
            feedback_frame: 0,
            targets: None,
            timer: GpuTimer::new(device, queue),
            gpu_world,
            center: world.center(),
            radius: world.radius(),
            world_visible: true,
            render_scale: 1.0,
            progressive: 1,
            shadows: ShadowMode::Soft,
            ray_cost: false,
            raster_near: 0.0,
            smooth_voxels: false,
            progressive_phase: 0,
            progressive_stamp: 0,
            world_revision: 0,
            seen_flight_version: 0,
            progressive_key: None,
            particles,
            flight_version: 0,
            flight_render_enabled: true,
            particle_count: 0,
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
        let compact = (size.0.div_ceil(2), size.1.div_ceil(2));
        let sample_color = sized_texture("progressive samples colour", HDR_FORMAT, usage, compact);
        let sample_aux = sized_texture("progressive samples depth", HISTORY_AUX_FORMAT, usage, compact);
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
            merge_group,
            raster_ids,
            hybrid_group,
        });
        // Fresh history textures hold no valid samples.
        self.progressive_key = None;
    }

    /// Advances the progressive phase, or starts a new view stamp when anything the history
    /// depends on changed. Returns the block edge (1 = off or samples), phase and stamp. The
    /// phase is the frame within a block cycle, or the sample index when accumulating.
    fn progressive_state(
        &mut self,
        camera: &Camera,
        internal: (u32, u32),
        debug_flags: u32,
        lighting: Vec4,
    ) -> (u32, u32, u32) {
        let accumulate = self.progressive == PROGRESSIVE_SAMPLES;
        let block = match self.progressive {
            2 | 4 => self.progressive,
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
                (self.progressive_phase + 1) % SAMPLE_WRAP
            } else {
                (self.progressive_phase + 1) % (block * block)
            };
        } else {
            self.progressive_key = Some(key);
            self.progressive_phase = 0;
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
    /// grid. Runs before the voxel upload so the grid and the cubes always describe one tick.
    fn sync_flights(&mut self, queue: &wgpu::Queue, world: &World) {
        let render_flights = !self.smooth_voxels;
        if world.flights_version() == self.flight_version
            && self.flight_render_enabled == render_flights
        {
            return;
        }
        self.flight_version = world.flights_version();
        self.flight_render_enabled = render_flights;
        if !render_flights {
            self.particle_count = 0;
            // Smooth mode represents only voxels that have landed in the world field.
            self.gpu_world.set_hidden(std::iter::empty());
            return;
        }
        let flights = &world.flights()[..world.flights().len().min(MAX_PARTICLES)];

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
            flights.iter().filter(|f| f.hides_destination).map(|f| f.destination()),
        );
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
        let (visible, outside) = visible_objects(&self.objects, position, view_proj);
        let needed = std::mem::size_of_val(visible.as_slice()) as u64;
        if needed > self.instances.size() {
            self.instances = create_instance_buffer(device, visible.len().next_power_of_two());
        }
        if !visible.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&visible));
        }
        self.instance_count = visible.len() as u32;
        self.outside_count = outside;
        self.object_view = Some(key);
        self.objects_dirty = false;
    }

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
        self.feedback_frame = self.feedback_frame.wrapping_add(1);
        let scale = self.render_scale.clamp(MIN_RENDER_SCALE, 1.0);
        let scaled = |v: u32| ((v as f32 * scale).round() as u32).max(1);
        let internal = (scaled(size.0), scaled(size.1));
        self.ensure_targets(device, internal);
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
                let flag = if b.valid { 1.0 } else { 2.0 };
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
        let accumulate = self.progressive == PROGRESSIVE_SAMPLES;
        let debug_flags = scene.show_flagged_chunks as u32
            | (self.ray_cost as u32) << 1
            | if accumulate { ACCUMULATE_FLAG } else { 0 }
            | if self.smooth_voxels { SMOOTH_FLAG } else { 0 };
        if !self.gpu_world.changed_regions.is_empty()
            || !self.gpu_world.edited_chunks.is_empty()
            || (!self.smooth_voxels && self.seen_flight_version != self.flight_version)
        {
            self.world_revision = self.world_revision.wrapping_add(1);
        }
        self.seen_flight_version = self.flight_version;
        let lighting = scene.sun_dir.normalize().extend(scene.sun_intensity);
        let (block, phase, stamp) = self.progressive_state(camera, internal, debug_flags, lighting);
        let edits = std::mem::take(&mut self.gpu_world.edited_chunks);
        let edit_rects = if block > 1 {
            edit_rects(&edits, self.gpu_world.dims(), camera.position, view_proj, internal)
        } else {
            Vec::new()
        };
        let changed = std::mem::take(&mut self.gpu_world.changed_regions);
        // The face set is built for the configured radius, so resolution changes do not
        // rebuild it; hits stop where a pixel spans a voxel, as traced rays do.
        let raster = self.raster_near > 0.0 && block == 1 && !accumulate && !self.smooth_voxels && self.world_visible && {
            let terrain = (self.terrain[0], self.terrain[1]);
            self.near_raster.prepare(queue, &self.gpu_world, camera.position, self.raster_near, &changed, self.center, terrain)
        };
        if !raster {
            self.near_raster.invalidate();
        }
        let raster_radius = if raster { self.raster_near.min(pixel_angle.recip()) } else { 0.0 };
        self.clipmaps.prepare(queue, camera.position, &changed, self.gpu_world.dims());
        let smooth_active = self.smooth_voxels && self.world_visible;
        self.smooth_volume.prepare(queue, camera.position, &changed, self.gpu_world.dims(), smooth_active);
        let uniforms = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            cam_pos: camera.position.extend(pixel_angle).to_array(),
            cam_right: (right * (tan_half * aspect)).extend(0.0).to_array(),
            cam_up: (up * tan_half).extend(0.0).to_array(),
            cam_fwd: forward.extend(0.0).to_array(),
            sun_dir: scene
                .sun_dir
                .normalize()
                .extend(scene.sun_intensity)
                .to_array(),
            earth_dir: earth_dir
                .extend(scene.earth_radius.sin().recip())
                .to_array(),
            earth_x: earth_x.extend(0.0).to_array(),
            earth_y: earth_y.extend(0.0).to_array(),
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
            params: [
                NEAR,
                internal.0 as f32 / size.0.max(1) as f32,
                internal.1 as f32 / size.1.max(1) as f32,
                self.shadows.softness(),
            ],
            lod_distances: [raster_radius, 0.0, 0.0, 2.0 * self.radius],
            terrain: self.terrain,
            dims: [
                self.gpu_world.dims(),
                debug_flags,
                self.feedback_frame,
                self.gpu_world.dims().div_ceil(8),
            ],
            anim: [scene.tick_alpha.clamp(0.0, 1.0), block as f32, phase as f32, stamp as f32],
            clip_levels: self.clipmaps.levels,
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        self.clipmaps.encode(
            encoder,
            &self.source_group,
            self.timer
                .as_ref()
                .map(|timer| wgpu::ComputePassTimestampWrites {
                    query_set: &timer.queries,
                    beginning_of_pass_write_index: Some(6),
                    end_of_pass_write_index: Some(7),
                }),
        );
        self.smooth_volume.encode(encoder, &self.source_group);
        if raster {
            self.near_raster.encode(
                encoder,
                &self.source_group,
                self.timer.as_ref().map(|timer| wgpu::ComputePassTimestampWrites {
                    query_set: &timer.queries,
                    beginning_of_pass_write_index: Some(10),
                    end_of_pass_write_index: Some(11),
                }),
            );
        }
        let targets = self.targets.as_ref().expect("targets created above");

        let timer = self.timer.as_ref();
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
            pass.set_pipeline(&self.raster_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_bind_group(1, &self.near_raster.geometry_group, &[]);
            pass.draw_indirect(&self.near_raster.alloc, 0);
        }
        if self.world_visible && accumulate {
            // The first sample replaces the history; later ones blend in with weight 1/(n+1).
            let weight = 1.0 / (phase.min(SAMPLE_WINDOW) + 1) as f64;
            let load = if phase == 0 {
                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
            } else {
                wgpu::LoadOp::Load
            };
            let attachment = |view| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })
            };
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("world (sample accumulation)"),
                    color_attachments: &[attachment(&targets.history_color), attachment(&targets.history_aux)],
                    depth_stencil_attachment: None,
                    timestamp_writes: timer.and_then(|t| t.writes(0)),
                    occlusion_query_set: None,
                });
                pass.set_blend_constant(wgpu::Color { r: weight, g: weight, b: weight, a: weight });
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_pipeline(&self.world_samples_pipeline);
                pass.draw(0..3, 0..1);
            }
            let mut pass = scene_pass(encoder, targets, None, "world fill", true, 0);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);
            pass.set_bind_group(1, &targets.fill_group, &[]);
            pass.set_pipeline(&self.world_fill_pipeline);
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
                pass.set_pipeline(&self.world_progressive_pipeline);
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
                pass.set_pipeline(&self.world_merge_pipeline);
                pass.draw(0..3, 0..1);
                if !edit_rects.is_empty() {
                    // After the merge, so these fresh pixels win over the sampled ones.
                    pass.set_pipeline(&self.world_direct_pipeline);
                    for &[x, y, w, h] in &edit_rects {
                        pass.set_scissor_rect(x, y, w, h);
                        pass.draw(0..3, 0..1);
                    }
                }
            }
            let mut pass = scene_pass(encoder, targets, None, "world fill", true, 0);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);
            pass.set_bind_group(1, &targets.fill_group, &[]);
            pass.set_pipeline(&self.world_fill_pipeline);
            pass.draw(0..3, 0..1);
        } else {
            let mut pass = scene_pass(encoder, targets, timer, "world", true, 0);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);
            if raster {
                pass.set_bind_group(1, &targets.hybrid_group, &[]);
                pass.set_pipeline(&self.world_hybrid_pipeline);
                pass.draw(0..3, 0..1);
            } else if self.world_visible {
                pass.set_pipeline(&self.world_pipeline);
                pass.draw(0..3, 0..1);
            }
        }
        // The ray cost view shows primary rays only; rasterized boxes would cover them.
        if self.world_visible && !self.ray_cost {
            let mut pass = scene_pass(encoder, targets, timer, "objects", false, 1);
            if self.particle_count > 0 && !self.smooth_voxels {
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_pipeline(&self.particle_pipeline);
                // Three camera-facing faces per cube (see vs_particle).
                pass.draw(0..18, 0..self.particle_count);
            }
            if self.instance_count > 0 {
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_pipeline(&self.object_pipeline);
                pass.set_vertex_buffer(0, self.instances.slice(..));
                pass.draw(0..18, 0..self.outside_count);
                if self.outside_count < self.instance_count {
                    pass.set_pipeline(&self.object_inside_pipeline);
                    pass.draw(0..36, self.outside_count..self.instance_count);
                }
            }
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
            encoder.resolve_query_set(&t.queries, 0..TIMESTAMPS, &t.resolve, 0);
            encoder.copy_buffer_to_buffer(&t.resolve, 0, &t.readback, 0, t.resolve.size());
        }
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
            objects: ms(1),
            composite: ms(2),
            raster: ms(4),
            mesh: ms(5),
        })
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
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(res * 4),
            rows_per_image: Some(res),
        },
        texture.size(),
    );
    for (m, (size, level)) in levels.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: m as u32 + 1,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(level),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size * 4),
                rows_per_image: Some(*size),
            },
            wgpu::Extent3d { width: *size, height: *size, depth_or_array_layers: 6 },
        );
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

#[cfg(test)]
mod tests {
    use super::*;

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
            shadows: ShadowMode::Soft,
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
                _ => view.shadows = ShadowMode::Hard,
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
            sun_dir: Vec3::Y,
            sun_intensity: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02,
            highlight: None,
            preview: None,
            show_flagged_chunks: false,
            time: 0.0,
            tick_alpha: 1.0,
        };
        let mut camera = progressive_test_view().camera;
        camera.position = world.center() + Vec3::Y * 66.0;
        let draw = |renderer: &mut VoxelRenderer, camera: &Camera| {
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
            renderer.shadows = if renderer.shadows == ShadowMode::Soft { ShadowMode::Hard } else { ShadowMode::Soft };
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
            sun_dir: Vec3::new(0.4, 1.0, 0.3).normalize(),
            sun_intensity: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02,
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
        let mut frame = |renderer: &mut VoxelRenderer, world: &mut World, radius: f32| {
            renderer.raster_near = radius;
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
            sun_dir: Vec3::Y,
            sun_intensity: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02,
            highlight: None,
            preview: None,
            show_flagged_chunks: false,
            time: 0.0,
            tick_alpha: 1.0,
        };
        let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, format, &world);
        let draw = |renderer: &mut VoxelRenderer, world: &mut World, camera: &Camera| {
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
            sun_dir: Vec3::Y,
            sun_intensity: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02,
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
    #[ignore = "requires a native GPU; checks that accumulated samples reduce shadow noise"]
    fn sample_accumulation_reduces_noise_and_restarts_on_change() {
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
            sun_dir: Vec3::new(0.7, 0.45, 0.3).normalize(),
            sun_intensity: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02,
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
        // Streaming uploads reset the history until the visible world has settled.
        let mut previous = draw(&mut renderer, &mut world, &camera);
        let mut settled = 0;
        for _ in 0..400 {
            let revision = renderer.world_revision;
            previous = draw(&mut renderer, &mut world, &camera);
            settled = if renderer.world_revision == revision { settled + 1 } else { 0 };
            if settled >= 16 {
                break;
            }
        }
        assert!(settled >= 16, "world never stopped changing");
        // A shadow toggle restarts the counter without moving the view.
        renderer.shadows = ShadowMode::Hard;
        draw(&mut renderer, &mut world, &camera);
        renderer.shadows = ShadowMode::Soft;
        previous = draw(&mut renderer, &mut world, &camera);
        assert_eq!(renderer.progressive_phase, 0);
        let stamp = renderer.progressive_stamp;
        let mut early = 0.0;
        let mut late = 0.0;
        for frame in 1..=160 {
            let image = draw(&mut renderer, &mut world, &camera);
            assert_eq!(renderer.progressive_stamp, stamp, "unexpected reset at frame {frame}");
            assert_eq!(renderer.progressive_phase, frame);
            let change = diff(&previous, &image);
            if frame <= 3 {
                early += change / 3.0;
            }
            if frame > 157 {
                late += change / 3.0;
            }
            previous = image;
        }
        println!("sample accumulation: frame-to-frame change {early:.4} over samples 1-3, {late:.4} over samples 158-160");
        assert!(early > 0.05, "fixture must show shadow noise, got {early}");
        assert!(late < early * 0.2, "noise did not shrink: {early} -> {late}");

        // World edits restart the accumulation.
        world.set(base + IVec3::new(10, 3, 10), rock);
        draw(&mut renderer, &mut world, &camera);
        assert_ne!(renderer.progressive_stamp, stamp, "voxel changes must reset history");
        assert_eq!(renderer.progressive_phase, 0);
    }
}
