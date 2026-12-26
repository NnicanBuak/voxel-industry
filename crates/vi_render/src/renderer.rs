use crate::PipelineGate as _;
use crate::model_gpu::DrawSet;
use vi_world::Flight;
use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Mat4, Quat, Vec2, Vec3, Vec4};
use vi_core::{MaterialRegistry, MaterialState};
use vi_world::{VoxelWorld, CHUNK_SIZE};

use crate::cave_stream_fog::{CaveFogUniform, CaveStreamFog};
use crate::clipmaps::{ClipLevel, Clipmaps, CLIP_LEVELS};
use crate::sample_budget::{SampleBudget, SamplesStats, SAMPLE_TILE};
use crate::sample_lighting::{self, LightLayouts, SampleLighting};
use crate::voxel_buffers::{GpuWorld, UploadStats};

/// Apparent angular radius of the sun disk, radians. Mirrors `SUN_RADIUS` in common.wgsl.
pub const SUN_ANGULAR_RADIUS: f32 = 0.010;
/// Near plane for rasterized objects and depth, voxels.
const NEAR: f32 = 0.05;
/// Dedicated foreground lens. It stays fixed even if the world camera changes FOV.
pub const VIEWMODEL_FOV_Y: f32 = 75.0 * std::f32::consts::PI / 180.0;
fn foreground_projection(aspect: f32) -> Mat4 {
    glam::camera::rh::proj::directx::perspective_infinite_reverse(VIEWMODEL_FOV_Y, aspect, NEAR)
}

#[test]
fn first_person_projection_has_its_own_lens_and_compatible_reversed_depth() {
    let aspect = 16.0/9.0;
    let foreground = foreground_projection(aspect);
    let wide_world = glam::camera::rh::proj::directx::perspective_infinite_reverse(100f32.to_radians(),aspect,NEAR);
    let narrow_world = glam::camera::rh::proj::directx::perspective_infinite_reverse(45f32.to_radians(),aspect,NEAR);
    let point = Vec3::new(1.0,-0.5,-4.0).extend(1.0);
    let screen = |m: Mat4| { let p=m*point; p.truncate()/p.w };
    assert!(screen(foreground).x > screen(wide_world).x);
    assert!(screen(foreground).x < screen(narrow_world).x);
    assert!((screen(foreground).z-screen(wide_world).z).abs() < 1e-6);
    assert!((screen(foreground).z-screen(narrow_world).z).abs() < 1e-6);
    assert!((screen(foreground).z-NEAR/4.0).abs() < 1e-6);
}

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Progressive history: reversed-Z depth (0 = sky) and the view stamp it was traced for.
const HISTORY_AUX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;
/// View stamps stay exactly representable in the f32 history channel.
const STAMP_WRAP: u32 = 1 << 20;
const FEEDBACK_WORDS: usize = 65_536;
/// Flights drawn at once; the rest of a very large event is not animated.
const MAX_PARTICLES: usize = 131_072;

fn depth_state(compare: wgpu::CompareFunction) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(compare),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

fn create_world_shader_module(
    device: &wgpu::Device,
    label: &'static str,
    common: &str,
    pass: &str,
) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: crate::shader_src::wgsl(&format!("const BUILDING_GRID_INV: f32 = {:?};\n{common}\n{pass}",
                vi_core::units::BUILDING_BLOCK_VOXELS.recip(),
            )),
    })
}

fn make_object_pipeline(device: &wgpu::Device, shader: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout,
    vertex: &'static str, fragment: &'static str, cull_mode: Option<wgpu::Face>, cache: Option<&wgpu::PipelineCache>) -> wgpu::RenderPipeline {
    let attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Float32x3, 3 => Uint32, 4 => Float32x4];
    let geometry = fragment == "fs_object_geometry" || fragment == "fs_debris_geometry";
    let wireframe = fragment == "fs_object_wire" || fragment == "fs_debris_wire";
    let marker = fragment.starts_with("fs_marker_");
    let constants = [("EVALUATE_SHADOWS", if geometry { 0.0 } else { 1.0 })];
    let mut targets = if geometry { sample_lighting::geometry_targets().to_vec() } else if fragment == "fs_object_samples" || fragment == "fs_debris_samples" { VoxelRenderer::history_targets(None).to_vec() } else { VoxelRenderer::hdr_targets().to_vec() };
    if matches!(fragment, "fs_debris" | "fs_debris_fast") {
        targets = DEBRIS_FORMATS.map(|format| Some(wgpu::ColorTargetState {
            format, blend: None, write_mask: wgpu::ColorWrites::ALL,
        })).to_vec();
    }
    if wireframe {
        targets[0].as_mut().unwrap().blend = Some(wgpu::BlendState::ALPHA_BLENDING);
    }
    let mut depth = depth_state(if fragment == "fs_marker_occluded" { wgpu::CompareFunction::Less } else { wgpu::CompareFunction::GreaterEqual });
    depth.depth_write_enabled = Some(!wireframe && !marker);
    device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
        multiview_mask: None,
        label: Some(fragment), layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader, entry_point: Some(vertex),
            buffers: &[Some(wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<ObjectInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance, attributes: &attributes })],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState { module: shader, entry_point: Some(fragment),
            targets: &targets, compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() } }),
        primitive: wgpu::PrimitiveState { cull_mode, ..Default::default() },
        depth_stencil: (fragment != "fs_debris_resolve").then_some(depth),
        multisample: Default::default(), cache,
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
    depth.depth_write_enabled = Some(!wireframe);
    device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
        multiview_mask: None,
        label: Some(fragment), layout: Some(layout),
        vertex: wgpu::VertexState { module: shader, entry_point: Some(if samples { "vs_particle_samples" } else { "vs_particle" }), buffers: &[],
            compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState { module: shader, entry_point: Some(fragment),
            targets: &targets, compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() } }),
        primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
        depth_stencil: Some(depth),
        multisample: Default::default(), cache,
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

/// Sun shadows of the world, buildings, models and flying voxels: all are voxel shadows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ShadowMode {
    /// One sun ray per voxel face and one depth-map read per voxel cell: edges follow the voxel grid.
    /// Saved as `Voxel`/`Soft` before the shadow rework.
    #[default]
    #[serde(alias = "Voxel", alias = "Soft")]
    Hard,
    /// Voxels split into half-voxel cells, blended trilinearly in world space: soft, continuous edges.
    Smooth,
    /// No sun rays: every surface facing the sun is lit.
    Off,
}

impl ShadowMode {
    /// `frame.params.w` in common.wgsl: 0 hard, 1 smooth, -1 off.
    fn shader_value(self) -> f32 {
        match self {
            Self::Hard => 0.0,
            Self::Smooth => 1.0,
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
/// Triangle wireframe diagnostic flag.
const WIREFRAME_FLAG: u32 = 16;
/// Benchmark isolation flag of [`VoxelRenderer::flat_shading`]; `DEBUG_FLAT_SHADING` in WGSL.
const FLAT_SHADING_FLAG: u32 = 2048;
/// Minimal stone detail and volumetric ice; `material_detail()` in WGSL.
const MATERIAL_DETAIL_FLAG: u32 = 0x2000_0000;
/// Enable half-voxel glTF surface texels in the model shader.
const MODEL_TEXEL_FLAG: u32 = 0x4000_0000;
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

/// Scissor rects (x, y, width, height) in internal pixels covering the edited 8Р В Р’В Р вЂ™Р’В Р В Р вЂ Р В РІР‚С™Р Р†РІР‚С›РЎС›Р В Р’В Р В Р вЂ№Р В Р вЂ Р В РІР‚С™Р Р†Р вЂљРЎС™ chunks of
/// each (region, chunk mask), grown by one voxel for smoothed normals and AO. Rows of marked
/// tiles become runs, so the draw count stays bounded by the screen size, not the edit count.
fn edit_rects(
    edits: &[(usize, u64)],
    dims: u32,
    camera: Vec3,
    view_proj: Mat4,
    internal: (u32, u32),
) -> Vec<[u32; 4]> {
    if edits.is_empty() { return Vec::new(); }
    // Reject a box only when all eight corners lie outside a common side
    // plane. In particular a distant edit straddling the eye plane does
    // not invalidate every cached pixel just because its projection diverges.
    let rows = view_proj.transpose();
    let planes = [rows.w_axis + rows.x_axis, rows.w_axis - rows.x_axis,
                  rows.w_axis + rows.y_axis, rows.w_axis - rows.y_axis];
    let outside = |center: Vec3, half: f32| planes.iter().any(|plane| {
        let normal = plane.truncate();
        normal.dot(center) + plane.w + normal.abs().element_sum() * half < -0.01
    });
    let (w, h) = internal;
    let full = vec![[0, 0, w, h]];
    let (tw, th) = (w.div_ceil(EDIT_TILE), h.div_ceil(EDIT_TILE));
    let mut tiles = vec![false; (tw * th) as usize];
    let n = dims as i32;
    let mut marked = 0;
    for &(region, mask) in edits {
        let r = region as i32;
        let origin = IVec3::new(r % n, r / n % n, r / (n * n)) * CHUNK_SIZE;
        let region_half = CHUNK_SIZE as f32 * 0.5;
        if outside(origin.as_vec3() - camera + region_half, region_half + 1.0) { continue; }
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
                _ if outside(min + 5.0, 5.0) => continue,
                // Still potentially visible across the eye plane.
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
    /// Placement allowed or blocked (red).
    pub valid: bool,
    /// Allowed, but crossing another building (yellow); ignored when `valid` is false.
    pub warning: bool,
    /// Shape of the building represented by the ghost.
    pub kind: PreviewKind,
    /// Half extents of one placement's collider, voxels; every placement of a row has the same.
    pub part_half_extents: Vec3,
    /// Placement centres in the ghost's local frame, with each half-height in w.
    pub parts: [[f32; 4]; 64],
}

/// Building types represented in the placement shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PreviewKind { Block = 0, Drill = 2, Platform = 3 }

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

impl ObjectInstance {
    /// Material flag for a rock or plasma facet in a meteor's far-visible wake.
    pub const METEOR: u32 = 1 << 11;
    /// Two bits above the meteor flag select a plasma color (zero for ordinary rock).
    pub const METEOR_PLASMA_SHIFT: u32 = 12;

    /// Markers and meteors have dedicated object shaders. Sending a meteor
    /// through the generic glTF bridge strips the plasma bits and far range.
    pub fn uses_object_pass(&self) -> bool {
        self.block < 0.0 || self.material & Self::METEOR != 0
    }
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
    /// Exposure multiplier before tone mapping (eye adaptation); 1 is neutral.
    pub exposure: f32,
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
    /// Material whose exposed voxel groups are highlighted.
    pub voxel_highlight: Option<u8>,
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
pub(crate) struct FrameUniforms {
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
    /// Half extents of one placement's collider in the ghost's frame, voxels.
    preview_part: [f32; 4],
    preview_parts: [[f32; 4]; 64],
    /// Near plane (voxels), internal/output resolution x and y, shadow mode (-1 off, 0 hard).
    params: [f32; 4],
    /// xyz reserved; w shadow reach in world voxels.
    lod_distances: [f32; 4],
    /// Minimum/maximum terrain height, height-map face resolution, surface material.
    terrain: [f32; 4],
    /// Core radius, cavity cell size, cavity chance as float bits; generator seed.
    generator: [u32; 4],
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
    /// x = first-person helmet visibility, y = radius beyond which no region holds explicit voxels,
    /// z = reflections enabled, w = Lipschitz constant of the height above the terrain field.
    helmet: [f32; 4],
    /// Lowest brick of the light window; |w| = log2 of its edge, negative while updating.
    light_origin: [i32; 4],
    /// x = cave ambient strength, y = lamp light gain, z = 1 while the light field holds ore glow,
    /// w = cave ambient radius (voxels).
    light_params: [f32; 4],
    /// Lowest region of the far light cascade, with the same encoding as light_origin.
    light_far: [i32; 4],
    /// xy = TAA jitter (internal pixels), z = composite reads the resolved TAA image.
    taa: [f32; 4],
    /// x = exposure, y = bloom strength, z = vignette, w = saturation.
    post: [f32; 4],
    /// x = contrast, y = split-toning strength, z = light shafts 0..1, w = dust motes 0..1.
    grade: [f32; 4],
    cave_fog: CaveFogUniform,
}

/// Default post-process look (bright sci-fi): visible glow, soft corners, saturated colours.
pub const DEFAULT_BLOOM_STRENGTH: f32 = 0.35;
pub const DEFAULT_VIGNETTE: f32 = 0.25;
pub const DEFAULT_SATURATION: f32 = 1.12;
pub const DEFAULT_CONTRAST: f32 = 1.08;
/// Strength of the purple-blue shadow / warm highlight split-toning.
const SPLIT_TONE_STRENGTH: f32 = 0.6;
/// Default fog tint (linear RGB); the shader tints it rose towards the sun and violet away from it.
pub const DEFAULT_FOG_COLOR: [f32; 3] = [0.60, 0.66, 0.86];
/// Default fog extinction per metre, tuned with the low fog layer of `volumetric_fog`.
pub const DEFAULT_FOG_DENSITY: f32 = 0.016;

/// Cave ambient strength (linear) that the "Cave Light" slider value 1.0 stands for.
pub const CAVE_AMBIENT_UNIT: f32 = crate::cave_ambient::STRENGTH_UNIT;
/// Default minimum cave ambient (linear) = slider 1.0.
pub const DEFAULT_CAVE_AMBIENT: f32 = CAVE_AMBIENT_UNIT;
/// Brick light window edge, bricks (a power of two): 64 bricks = 51 m around the camera.
const LIGHT_WINDOW: i32 = 64;
/// Upload data of the light window's changed slabs, built in parallel: one slab samples the
/// neighbours of every opaque brick, and dozens change at once while new ground streams in.
fn slab_samples_parallel(field: &mut vi_world::light::LightField) -> Vec<(usize, Vec<f32>)> {
    use rayon::prelude::*;
    let dirty = field.take_dirty_slabs();
    let field = &*field;
    dirty.into_par_iter().map(|z| {
        let mut samples = Vec::new();
        field.slab_samples(z, &mut samples);
        (z, samples)
    }).collect()
}

/// CPU time per frame spent on light propagation, milliseconds.
const LIGHT_BUDGET_MS: f32 = 1.5;
/// Light operations between budget checks. One operation can classify a whole 8Ві brick of a
/// procedural region (512 generator samples), so 2048 at once overran the budget by 20 ms.
const LIGHT_OPS_STEP: usize = 64;
/// First entry of the light window in the materials buffer (vec4 index; f32 per brick).
const LIGHT_BASE_VEC4: u64 = 256;
/// Far light cascade edge, regions (a power of two): 64 regions = 205 m around the camera. One cell
/// is a whole 32Ві region, so caves far beyond the brick window stay dark without 64Г— the memory.
const FAR_LIGHT_WINDOW: i32 = 64;
/// First entry of the far window in the materials buffer, right behind the brick window.
const LIGHT_FAR_BASE_VEC4: u64 = LIGHT_BASE_VEC4 + (LIGHT_WINDOW as u64).pow(3) / 4;

/// Brick light field and its upload state, see `vi_world::light`.
struct LightRuntime {
    field: vi_world::light::LightField,
    /// Region-resolution cascade for everything beyond the brick window.
    far: vi_world::light::LightField,
    /// Both windows have been placed and their first batch uploaded.
    synced: bool,
    /// Voxel radius above which nothing solid exists.
    top_radius: f32,
    flashlight: bool,
    extra_emitters: Vec<(IVec3, u8)>,
    /// CPU time and flood steps of the last sync, for the F3 panel.
    last_ms: f32,
    last_ops: usize,
}

impl LightRuntime {
    fn new(world: &VoxelWorld) -> Self {
        let (_, max) = world.generator().height_range_global();
        Self {
            field: vi_world::light::LightField::new(LIGHT_WINDOW),
            far: vi_world::light::LightField::new(FAR_LIGHT_WINDOW),
            synced: false,
            top_radius: max + 8.0,
            flashlight: false,
            extra_emitters: Vec::new(),
            last_ms: 0.0,
            last_ops: 0,
        }
    }

    fn window_uniform(&self, field: &vi_world::light::LightField) -> [i32; 4] {
        if !self.synced {
            return [0; 4];
        }
        let o = field.origin();
        let log_size = field.size().trailing_zeros() as i32;
        [o.x, o.y, o.z, if field.is_settled() { log_size } else { -log_size }]
    }
}

/// One in-flight voxel as the particle shader reads it (48 bytes, matches `Flight` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuFlight {
    from: [f32; 3],
    material: u32,
    to: [f32; 3],
    age: f32,
    radius: f32,
    /// Vertex count of this size batch, also the stride between Samples phases.
    vertices: u32,
    /// Three signed normalized bytes and the flight tag in the high byte.
    normal_and_tag: u32,
    duration: f32,
}

/// A flight's shader payload and size batch are immutable until the next
/// simulation flight version. Packing/size sorting once per tick avoids
/// repeating this work every displayed frame during a large debris burst.
fn pack_flight(f: Flight) -> GpuFlight {
    GpuFlight {
        from: f.from.to_array(), material: f.material as u32, to: f.to.to_array(),
        age: f.age as f32, radius: f.radius, vertices: sand_ball_vertices(f.radius),
        normal_and_tag: flight_normal_and_tag(f.source_normal, f.tag), duration: f.duration.max(1) as f32,
    }
}

fn prepare_flight_candidates(out: &mut Vec<GpuFlight>, flights: &[Flight]) {
    out.clear();
    out.reserve(flights.len());
    // Equivalent to the previous stable size sort: cubes keep their source
    // order, and equal-size balls do too. Only the usually tiny ball suffix
    // needs sorting, not tens of thousands of identical-key cubes.
    out.extend(flights.iter().filter(|f| f.radius <= 0.0).copied().map(pack_flight));
    let cubes = out.len();
    out.extend(flights.iter().filter(|f| f.radius > 0.0).copied().map(pack_flight));
    out[cubes..].sort_by_key(|f| f.vertices);
}

fn select_particle_instances(candidates: &[GpuFlight], view: &ParticleView, alpha: f32,
    instances: &mut Vec<GpuFlight>, ball_draws: &mut Vec<(u32,std::ops::Range<u32>)>) -> u32 {
    instances.clear();
    ball_draws.clear();
    let mut cubes = 0;
    for &f in candidates.iter().filter(|f| view.visible_gpu(f, alpha)) {
        let index = instances.len() as u32;
        if f.radius == 0.0 { cubes += 1; }
        else if let Some((_,range)) = ball_draws.last_mut().filter(|(v,_)| *v == f.vertices) {
            range.end = index + 1;
        } else {
            ball_draws.push((f.vertices,index..index+1));
        }
        instances.push(f);
    }
    cubes
}

fn flight_normal_and_tag(normal: Vec3, tag: u8) -> u32 {
    let [x, y, z] = normal.to_array().map(|n| (n.clamp(-1.0, 1.0) * 127.0).round() as i8 as u8);
    u32::from_le_bytes([x, y, z, tag])
}

/// Six directions, one quad per column of the discrete sphere's bounding grid.
fn sand_ball_vertices(radius: f32) -> u32 {
    let side = 2 * (radius - 0.5).max(0.0).floor() as u32 + 1;
    36 * side * side
}

/// Cull subpixel geometry using a conservative projected bounding sphere.
/// Three pixels is a starting quality threshold, independent of material/physics size.
const MIN_PARTICLE_PIXELS: f32 = 3.0;
struct ParticleView {
    position: Vec3,
    forward: Vec3,
    focal: f32,
}
impl ParticleView {
    fn new(camera: &Camera, height: u32) -> Self {
        Self { position: camera.position, forward: camera.forward.normalize_or_zero(),
            focal: height.max(1) as f32 / (2.0 * (camera.fov_y * 0.5).tan()) }
    }
    #[cfg(test)]
    fn visible(&self, f: &Flight, alpha: f32) -> bool {
        self.visible_parts(f.from,f.to,f.radius,f.age as f32,f.duration.max(1) as f32,f.tag,alpha)
    }
    fn visible_gpu(&self, f: &GpuFlight, alpha: f32) -> bool {
        // Packing preserves every field used by CPU visibility exactly; no
        // duplicate Flight representation is needed for the draw cache.
        self.visible_parts(Vec3::from_array(f.from),Vec3::from_array(f.to),f.radius,f.age,f.duration,
            (f.normal_and_tag >> 24) as u8,alpha)
    }
    fn visible_parts(&self, from: Vec3, to: Vec3, flight_radius: f32, age: f32, duration: f32, tag: u8, alpha: f32) -> bool {
        let size = if flight_radius > 0.0 { 2.0 * flight_radius } else { 1.0 };
        let radius = (if flight_radius > 0.0 { flight_radius + 0.5 * 3.0_f32.sqrt() } else { 0.5 * 3.0_f32.sqrt() })
            + if tag == vi_world::FLIGHT_TAG_ROCKET { 1.5 } else { 0.0 };
        let t = ((age + alpha.clamp(0.0, 1.0)) / duration).clamp(0.0, 1.0);
        let progress = if tag == vi_world::FLIGHT_TAG_ROCKET { t * t } else { t };
        let center = from.lerp(to, progress) + Vec3::splat(size * 0.5);
        let depth = (center - self.position).dot(self.forward);
        if depth + radius <= NEAR { return false; }
        2.0 * radius * self.focal >= MIN_PARTICLE_PIXELS * (depth - radius).max(NEAR)
    }
}
#[cfg(test)]
fn particle_visible(f: &Flight, camera: &Camera, height: u32, alpha: f32) -> bool {
    ParticleView::new(camera, height).visible(f, alpha)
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
        if flight.radius > 0.0 || flight.age != 0 || !materials.is_granular(flight.material)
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
    draw_radius: f32,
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
        let draw_radius = if object.material & ObjectInstance::METEOR != 0 && draw_radius > 0.0 {
            draw_radius.max(420.0 * vi_core::units::VOXELS_PER_METRE)
        } else {
            draw_radius
        };
        if !within_object_radius(center, radius, draw_radius) { continue; }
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

/// Rock-fragment boxes in the view and within the draw radius. Unsorted: the depth test orders
/// them, and a camera inside a box is kept (its back faces are shaded).
fn visible_debris(boxes: &[ObjectInstance], position: Vec3, view_proj: Mat4, draw_radius: f32) -> Vec<ObjectInstance> {
    let rows = view_proj.transpose();
    let planes = [
        rows.w_axis + rows.x_axis,
        rows.w_axis - rows.x_axis,
        rows.w_axis + rows.y_axis,
        rows.w_axis - rows.y_axis,
        rows.w_axis - rows.z_axis,
    ].map(|p| p / p.truncate().length());
    boxes.iter().copied().filter(|object| {
        let center = Vec3::from_array(object.center) - position;
        let radius = Vec3::from_array(object.half_extents).length();
        within_object_radius(center, radius, draw_radius)
            && !planes.iter().any(|p| p.dot(center.extend(1.0)) < -radius - NEAR)
    }).collect()
}

/// How far (voxels) a primary ray that starts inside solid terrain looks for air before it ends as
/// a miss. Mirrors `SEEK_AIR_RANGE` in common.wgsl; without it every ray from inside rock walks
/// solid chunks until it leaves the moon.
#[cfg(test)]
pub(crate) const SEEK_AIR_RANGE: f32 = 256.0;

/// X-ray is on only when requested and the camera is inside solid material.
pub(crate) fn xray_active(requested: bool, camera_in_solid: bool) -> bool {
    requested && camera_in_solid
}

/// Whether the voxel world is traced this frame: not from inside solid material, unless X-ray.
pub(crate) fn world_traced(world_visible: bool, camera_in_solid: bool, xray_requested: bool) -> bool {
    world_visible && (!camera_in_solid || xray_requested)
}

/// The fast world remains sufficient while RT is merely preparing. A known
/// RT failure/unsupported resolution may use the existing cached fallback;
/// don't compile unrelated cached GI and HVIC just for a few pending frames.
fn cached_fallback_allowed(mode: crate::rt::RenderMode, rt_failed: bool, rt_resolution_unavailable: bool) -> bool {
    mode != crate::rt::RenderMode::Rt || rt_failed || rt_resolution_unavailable
}

/// Cull whole bounds, rather than individual faces or a screen-space pixel threshold.
pub(crate) fn within_object_radius(relative_center: Vec3, bounds_radius: f32, draw_radius: f32) -> bool {
    relative_center.length_squared() <= (draw_radius.max(0.0) + bounds_radius).powi(2)
}

/// GPU time spent in each pass of the last measured frame, milliseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct PassTimes {
    /// Normal-page invalidation and bounded GPU precomputation.
    pub normals: f32,
    pub cache: f32,
    /// Ray tracing path: primary rays into the G-buffer, then sun shadows (profiling only);
    /// its lighting is part of `world`.
    pub rt_trace: f32,
    pub rt_shadow: f32,
    pub gi: f32,
    pub clipmaps: f32,
    pub world: f32,
    /// Primary-ray surface search alone: the world pass with shadows and AO off (profiling only,
    /// an extra pass that the game does not run). Lighting is `world - surface`.
    pub surface: f32,
    pub objects: f32,
    pub composite: f32,
    /// Temporal anti-aliasing resolve (only with TAA on).
    pub taa: f32,
    /// Cached tracer's hit pass (Smoothness Quality Screen only); `world` is then the shading pass.
    pub cache_hits: f32,
    pub vortex: f32,
    /// Separate glTF pass (profiling only).
    pub models: f32,
    /// Depth-only sun pass of actual glTF triangles.
    pub model_shadows: f32,
    /// Smoke/dust pass (profiling only).
    pub smoke: f32,
    /// Flying voxel cubes (profiling splits them from the legacy boxes).
    pub particles: f32,
    /// Legacy box objects (profiling splits them from the voxel particles).
    pub boxes: f32,
    /// Depth-only sun pass of the first-person tools' own shadow map.
    pub viewmodel_shadows: f32,
    /// First-person tools pass.
    pub viewmodels: f32,
    /// Whole frame on the GPU, from its first to its last command: gaps, copies and untimed
    /// passes included. Zero without encoder timestamps; not part of [`Self::total`].
    pub frame: f32,
}

impl PassTimes {
    /// Encoder timestamps include gaps and passes such as bloom. Older devices
    /// expose only per-pass timestamps.
    pub fn budget_ms(&self) -> f32 {
        if self.frame.is_finite() && self.frame > 0.0 { self.frame } else { self.total() }
    }

    /// Everything the GPU spent on the frame, without the diagnostic split passes.
    pub fn total(&self) -> f32 {
        self.normals + self.world + self.cache + self.rt_trace + self.rt_shadow + self.models + self.model_shadows
            + self.particles + self.smoke + self.boxes + self.clipmaps + self.gi + self.vortex + self.composite + self.taa
            + self.viewmodel_shadows + self.viewmodels + self.cache_hits
    }

    fn from_ticks(ticks: &[u64], period: f32) -> Self {
        let ms = |i: usize| ticks[i * 2 + 1].saturating_sub(ticks[i * 2]) as f32 * period / 1e6;
        Self {
            normals: ms(SLOT_NORMALS),
            clipmaps: ms(SLOT_CLIPMAPS),
            world: ms(SLOT_WORLD),
            surface: ms(SLOT_SURFACE),
            cache: ms(SLOT_CACHE),
            rt_trace: ms(SLOT_RT_TRACE),
            rt_shadow: ms(SLOT_RT_SHADOW),
            gi: ms(SLOT_GI),
            objects: ms(SLOT_BOXES) + ms(SLOT_PARTICLES),
            composite: ms(SLOT_COMPOSITE),
            taa: ms(SLOT_TAA),
            cache_hits: ms(SLOT_CACHE_HITS),
            vortex: ms(SLOT_VORTEX),
            models: ms(SLOT_MODELS),
            model_shadows: ms(SLOT_MODEL_SHADOWS),
            smoke: ms(SLOT_SMOKE),
            particles: ms(SLOT_PARTICLES),
            boxes: ms(SLOT_BOXES),
            viewmodel_shadows: ms(SLOT_VIEWMODEL_SHADOWS),
            viewmodels: ms(SLOT_VIEWMODELS),
            frame: ms(SLOT_FRAME),
        }
    }
}

/// Asynchronously collected GPU timings and the bookkeeping needed to trust them.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuTimings {
    /// The adapter supports timestamp queries; without it nothing can be measured.
    pub supported: bool,
    /// Newest completed measurement, a few frames old at most.
    pub latest: Option<PassTimes>,
    /// Measurements read back since profiling was last enabled.
    pub measured: u32,
    /// Frames whose timestamps could not be read because every readback slot was busy.
    pub skipped: u32,
}

/// Per-frame counters of the renderer, independent of timestamp support.
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderFrameStats {
    /// Render-pass draw calls recorded for the last frame (compute dispatches excluded).
    pub draw_calls: u32,
    pub models_drawn: u32,
    pub models_culled: u32,
    pub model_draw_calls: u32,
    /// Airborne draw instances; one coherent voxel sphere may contain multiple voxels.
    pub flying_voxels: u32,
    /// Smoke/dust puffs drawn.
    pub smoke_puffs: u32,
    pub legacy_boxes: u32,
    /// Bytes written with `queue.write_*` since the previous frame.
    pub upload_bytes: u64,
}

static UPLOAD_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts bytes sent to the GPU through the queue; read once per frame by the renderer.
pub(crate) fn note_upload(bytes: usize) {
    UPLOAD_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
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
    /// Timestamps can be written between passes, so the whole frame can be timed.
    frame_span: bool,
    /// Non-blocking readback queue used by the F3 screen.
    ring: Vec<TimerSlot>,
    latest: std::cell::Cell<Option<PassTimes>>,
    measured: std::cell::Cell<u32>,
    skipped: std::cell::Cell<u32>,
}

/// One buffered frame of timestamps on its way to the CPU.
struct TimerSlot {
    buffer: wgpu::Buffer,
    state: std::sync::Arc<std::sync::atomic::AtomicU8>,
}

const SLOT_FREE: u8 = 0;
/// The copy is in a command buffer that has been (or is about to be) submitted.
const SLOT_RECORDED: u8 = 1;
const SLOT_MAPPING: u8 = 2;
const SLOT_READY: u8 = 3;
const SLOT_FAILED: u8 = 4;
/// Frames buffered for timestamp readback; a busy ring skips measurements instead of waiting.
const TIMER_RING: usize = 4;

// Timestamp pair index of each timed pass. Control slots feed the Cached Progressive budget and
// are written whenever it is active; the rest exist only while profiling.
const SLOT_WORLD: usize = 0;
/// Legacy boxes; also the whole object pass when not profiling.
const SLOT_BOXES: usize = 1;
const SLOT_COMPOSITE: usize = 2;
const SLOT_CLIPMAPS: usize = 3;
const SLOT_CACHE: usize = 6;
const SLOT_GI: usize = 9;
/// Hit-resolve pass of the cached tracer while screen-space smoothing splits it from shading.
const SLOT_CACHE_HITS: usize = 11;
const SLOT_MODELS: usize = 12;
const SLOT_SMOKE: usize = 13;
const SLOT_PARTICLES: usize = 14;
const SLOT_VORTEX: usize = 15;

const SLOT_MODEL_SHADOWS: usize = 16;
const SLOT_SURFACE: usize = 17;
const SLOT_RT_TRACE: usize = 18;
const SLOT_RT_SHADOW: usize = 19;
const SLOT_VIEWMODEL_SHADOWS: usize = 20;
const SLOT_VIEWMODELS: usize = 21;
/// Encoder timestamps around the whole frame (see [`GpuTimer::frame_writes`]).
const SLOT_FRAME: usize = 23;
const SLOT_NORMALS: usize = 25;
const SLOT_TAA: usize = 26;
const TIMESTAMPS: u32 = 54;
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
            frame_span: device.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
            written: std::cell::Cell::new(0),
            ring: (0..TIMER_RING)
                .map(|_| TimerSlot {
                    buffer: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("timer ring"),
                        size,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }),
                    state: Default::default(),
                })
                .collect(),
            latest: Default::default(),
            measured: Default::default(),
            skipped: Default::default(),
        })
    }

    /// Reads finished slots and starts mapping recorded ones. Never waits for the GPU:
    /// results arrive through the device poll the frame loop already performs.
    fn poll_ring(&self) {
        use std::sync::atomic::Ordering::{Acquire, Release};
        for slot in &self.ring {
            match slot.state.load(Acquire) {
                SLOT_READY => {
                    {
                        let data = slot.buffer.slice(..).get_mapped_range().unwrap();
                        let ticks: &[u64] = bytemuck::cast_slice(&data);
                        self.latest.set(Some(PassTimes::from_ticks(ticks, self.period)));
                    }
                    slot.buffer.unmap();
                    self.measured.set(self.measured.get() + 1);
                    slot.state.store(SLOT_FREE, Release);
                }
                SLOT_FAILED => {
                    self.skipped.set(self.skipped.get() + 1);
                    slot.state.store(SLOT_FREE, Release);
                }
                SLOT_RECORDED => {
                    slot.state.store(SLOT_MAPPING, Release);
                    let state = slot.state.clone();
                    slot.buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
                        state.store(if result.is_ok() { SLOT_READY } else { SLOT_FAILED }, Release);
                    });
                }
                _ => {}
            }
        }
    }

    /// Forgets old results, e.g. when profiling starts, so stale frames are never shown.
    fn reset_results(&self) {
        self.latest.set(None);
        self.measured.set(0);
        self.skipped.set(0);
    }

    fn timings(&self) -> GpuTimings {
        GpuTimings { supported: true, latest: self.latest.get(), measured: self.measured.get(), skipped: self.skipped.get() }
    }

    fn writes(&self, pass: u32) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.mark_written(pass);
        Some(wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(pass * 2),
            end_of_pass_write_index: Some(pass * 2 + 1),
        })
    }

    /// Start on the first compute pass, end on a later render pass: one slot spans both.
    fn split_writes(&self, pass: u32) -> (wgpu::ComputePassTimestampWrites<'_>, wgpu::RenderPassTimestampWrites<'_>) {
        self.mark_written(pass);
        (wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(pass * 2),
            end_of_pass_write_index: None,
        }, wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: None,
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

    /// Start or end of the whole-frame span; a no-op without encoder timestamps.
    fn frame_writes(&self, encoder: &mut wgpu::CommandEncoder, end: bool) {
        if !self.frame_span {
            return;
        }
        if !end {
            self.mark_written(SLOT_FRAME as u32);
        }
        encoder.write_timestamp(&self.queries, SLOT_FRAME as u32 * 2 + end as u32);
    }

    fn mark_written(&self, pass: u32) {
        assert!(pass < TIMED_PASSES);
        self.written.set(self.written.get() | (1 << pass));
    }

    /// `async_readback` queues the results for [`Self::poll_ring`]; `blocking` keeps the
    /// single buffer that [`VoxelRenderer::read_pass_times`] maps after waiting (benchmarks).
    fn resolve_written(&self, encoder: &mut wgpu::CommandEncoder, async_readback: bool, blocking: bool) {
        // wgpu 25 does not track query initialization. Its Vulkan backend resolves with
        // WAIT, so resolving an omitted pass can hang and lose the device depending on
        // the driver. Resolve only timestamps recorded in this frame, including startup
        // and debug modes. Clear skipped results to avoid stale timings after a mode switch.
        encoder.clear_buffer(&self.resolve, 0, None);
        for (queries, aligned, packed) in timer_resolves(self.written.replace(0)) {
            encoder.resolve_query_set(&self.queries, queries, &self.query_resolve, aligned);
            encoder.copy_buffer_to_buffer(&self.query_resolve, aligned, &self.resolve, packed, TIMER_PAIR_BYTES);
        }
        if blocking {
            encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, self.resolve.size());
        }
        if async_readback {
            use std::sync::atomic::Ordering::{Acquire, Release};
            match self.ring.iter().find(|slot| slot.state.load(Acquire) == SLOT_FREE) {
                Some(slot) => {
                    encoder.copy_buffer_to_buffer(&self.resolve, 0, &slot.buffer, 0, self.resolve.size());
                    slot.state.store(SLOT_RECORDED, Release);
                }
                None => self.skipped.set(self.skipped.get() + 1),
            }
        }
    }
}

/// Size-dependent render targets.
struct Targets {
    size: (u32, u32),
    hdr: wgpu::TextureView,
    depth: wgpu::TextureView,
    viewmodel_depth: wgpu::TextureView,
    composite_group: wgpu::BindGroup,
    bloom: crate::bloom::BloomChain,
    /// Progressive mode: traced pixels persist here between frames.
    history_color: wgpu::TextureView,
    history_aux: wgpu::TextureView,
    fill_group: wgpu::BindGroup,
    /// Progressive mode: this frame's samples, one per block, sized for 2x2 blocks.
    sample_color: wgpu::TextureView,
    sample_aux: wgpu::TextureView,
    sample_depth: wgpu::TextureView,
    merge_group: wgpu::BindGroup,
    /// Scene depth for the smoke pass, which draws over `hdr` without a depth attachment.
    smoke_group: wgpu::BindGroup,
}

#[derive(Clone, Default)]
pub(crate) struct PreparedModePipelines {
    full_world: Option<crate::rt::DdaPipelines>,
    progressive: Option<wgpu::RenderPipeline>,
    direct: Option<wgpu::RenderPipeline>,
    samples: Option<wgpu::RenderPipeline>,
    samples_merge: Option<wgpu::RenderPipeline>,
    merge: Option<wgpu::RenderPipeline>,
    fill: Option<wgpu::RenderPipeline>,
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

const DEBRIS_FORMATS: [wgpu::TextureFormat; 2] =
    [wgpu::TextureFormat::Rgba32Uint, wgpu::TextureFormat::Rg32Uint];

// The bind group owns its views. Create scratch attachments only for a frame
// with visible fragments and reuse them across consecutive frames of a collapse.
struct DebrisTargets {
    size: (u32, u32),
    views: [wgpu::TextureView; 2],
    group: wgpu::BindGroup,
}

impl DebrisTargets {
    fn new(device: &wgpu::Device, size: (u32, u32), layout: &wgpu::BindGroupLayout) -> Self {
        let views = DEBRIS_FORMATS.map(|format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("debris surface"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                format, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }).create_view(&Default::default())
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("debris surface"), layout,
            entries: &[0, 1].map(|binding| wgpu::BindGroupEntry {
                binding, resource: wgpu::BindingResource::TextureView(&views[binding as usize]),
            }),
        });
        Self { size, views, group }
    }
}

#[derive(Clone)]
struct DebrisResolve {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

#[derive(Clone)]
pub(crate) struct WireframePipelines {
    scene: ScenePipelines,
}

#[derive(Clone)]
pub(crate) struct ScenePipelines {
    objects: wgpu::RenderPipeline,
    inside: wgpu::RenderPipeline,
    /// Ray-marched rock fragments (`vs_debris` boxes).
    debris: wgpu::RenderPipeline,
    particles: wgpu::RenderPipeline,
}

#[derive(Clone)]
pub(crate) struct BasePipelines {
    source_layout: wgpu::BindGroupLayout,
    clipmap_pipeline: crate::clipmaps::ClipmapPipeline,
    normal_pipelines: crate::voxel_normals::NormalPipelines,
    pub(crate) layout: wgpu::BindGroupLayout,
    composite_layout: wgpu::BindGroupLayout,
    fill_layout: wgpu::BindGroupLayout,
    scene_layout: wgpu::PipelineLayout,
    fill_pipeline_layout: wgpu::PipelineLayout,
    smoke_layout: wgpu::BindGroupLayout,
    smoke_pipeline_layout: wgpu::PipelineLayout,
    world_shader: wgpu::ShaderModule,
    scene_object_shader: wgpu::ShaderModule,
    scene_particle_shader: wgpu::ShaderModule,
    sky_pipeline: wgpu::RenderPipeline,
    world_pipeline: wgpu::RenderPipeline,
    object_inside_pipeline: wgpu::RenderPipeline,
    object_pipeline: wgpu::RenderPipeline,
    debris_pipeline: wgpu::RenderPipeline,
    debris_resolve: DebrisResolve,
    marker_visible_pipeline: wgpu::RenderPipeline,
    marker_occluded_pipeline: wgpu::RenderPipeline,
    particle_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    history_seed_pipeline: wgpu::RenderPipeline,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum LightingQuality {
    Low,
    #[default]
    Medium,
    High,
}

impl LightingQuality {
    pub(crate) fn budget_scale(self) -> f32 {
        match self { Self::Low => 0.5, Self::Medium => 1.0, Self::High => 2.0 }
    }
}

#[cfg(windows)]
fn current_thread_cpu_ms() -> Option<f64> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn GetThreadTimes(
            thread: *mut std::ffi::c_void,
            creation: *mut [u32; 2],
            exit: *mut [u32; 2],
            kernel: *mut [u32; 2],
            user: *mut [u32; 2],
        ) -> i32;
    }
    let (mut creation, mut exit, mut kernel, mut user) = ([0; 2], [0; 2], [0; 2], [0; 2]);
    // GetCurrentThread is a pseudo-handle and needs no cleanup. FILETIME is two u32 words.
    let success = unsafe {
        GetThreadTimes(GetCurrentThread(), &mut creation, &mut exit, &mut kernel, &mut user)
    };
    let ticks = |[low, high]: [u32; 2]| (u64::from(high) << 32) | u64::from(low);
    (success != 0).then(|| (ticks(kernel) + ticks(user)) as f64 / 10_000.0)
}

#[cfg(not(windows))]
fn current_thread_cpu_ms() -> Option<f64> { None }

#[derive(Clone, Copy, Debug, Default)]
pub struct UploadPrepTimes {
    pub feedback_ms: f32,
    pub world_stream_ms: f32,
    pub mirror_ms: f32,
    /// Parts of `mirror_ms` outside the voxel mirror: light field and in-flight voxels, ms.
    pub light_ms: f32,
    pub flights_ms: f32,
    pub rt_ms: f32,
    pub rt_queue_ms: f32,
    pub bindings_ms: f32,
    pub render_thread_cpu_ms: Option<f32>,
    /// Work of the last sync: per stage, by reason, and the streaming counters of the world.
    pub stages: crate::work_ledger::StageLedger,
    pub ledger: crate::work_ledger::WorkLedger,
    pub stream: vi_world::StreamFrameStats,
}

/// Renders a frame in three passes: the voxel world raymarched into an HDR target with depth,
/// buildings rasterized on top with depth testing, and a composite pass that tone maps and
/// adds display-space effects into the output view.
pub struct VoxelRenderer {
    pub upload_prep: UploadPrepTimes,
    cached_renderer: Option<crate::cached::CachedRenderer>,
    pub gi: bool,
    /// A startup worker owns selected effect compilation. Render a cheap fallback rather
    /// than waiting on an in-progress process-registry OnceLock on the frame thread.
    pub defer_unready_effects: bool,
    /// Until the selected-mode isolated native receipt succeeds, only verified base shaders run.
    pub startup_base_only: bool,
    /// Indirect light from the world-space HVIC; `false` keeps the screen-space GI as a reference.
    pub hvic: bool,
    /// Temporal anti-aliasing and upscaling of the standard world pass (see `taa.rs`); off by default.
    pub taa: bool,
    taa_state: Option<crate::taa::Taa>,
    bloom_pipelines: Option<crate::bloom::BloomPipelines>,
    clipmaps: Clipmaps,
    sky_pipeline: wgpu::RenderPipeline,
    world_pipeline: wgpu::RenderPipeline,
    full_world_pipeline: Option<crate::rt::DdaPipelines>,
    #[cfg(test)]
    reference_world_pipeline: Option<wgpu::RenderPipeline>,
    dda_frame: Option<crate::rt::DdaFrame>,
    dda_capable: bool,
    dda_resolution_supported: bool,
    dda_required_fallback: bool,
    history_seed_pipeline: wgpu::RenderPipeline,
    world_progressive_pipeline: Option<wgpu::RenderPipeline>,
    /// Progressive mode: traces every pixel of screen tiles covering edited voxels.
    world_direct_pipeline: Option<wgpu::RenderPipeline>,
    /// Samples mode: full-resolution trace blended into the history as a running average.
    world_samples_pipeline: Option<wgpu::RenderPipeline>,
    /// Split-lighting Samples: buildings and flights into the full-resolution surface buffers.
    /// The world variant lives in `cached_traces.geometry`.
    geometry_scene: Option<ScenePipelines>,
    light_trace_pipeline: Option<wgpu::RenderPipeline>,
    light_history_pipeline: Option<wgpu::RenderPipeline>,
    light_compose_pipeline: Option<wgpu::RenderPipeline>,
    lighting_layouts: LightLayouts,
    sample_lighting: Option<SampleLighting>,
    world_samples_merge_pipeline: Option<wgpu::RenderPipeline>,
    world_merge_pipeline: Option<wgpu::RenderPipeline>,
    world_fill_pipeline: Option<wgpu::RenderPipeline>,
    world_shader: wgpu::ShaderModule,
    pipeline_cache: Option<std::sync::Arc<crate::ShaderCache>>,
    scene_pipeline_layout: wgpu::PipelineLayout,
    fill_pipeline_layout: wgpu::PipelineLayout,
    cached_traces: CachedTraces,
    pending_mode_pipelines: Option<std::sync::mpsc::Receiver<PreparedModePipelines>>,
    fill_layout: wgpu::BindGroupLayout,
    wire_pipelines: Option<WireframePipelines>,
    /// Triangle diagnostic, independent of normal render and lighting settings.
    pub wireframe: bool,
    /// Blue grid on the visible voxel faces, independent of triangle wireframe.
    pub surface_grid: bool,
    pub normals_debug: bool,
    /// World-only structure view with `ray_cost`: 1 traversal tree (node size), 2 residency.
    pub structure_debug: u32,
    /// Light-channel debug view (0 off, 1..5; see `light_channel` in common.wgsl). Needs `normals_debug`.
    pub light_debug: u32,
    /// HVIC cell view in place of the shaded image (Cached mode; forces GI with HVIC).
    pub hvic_debug: bool,
    /// Per-voxel normals of natural ground: settings and bounded GPU page cache.
    pub normals: crate::voxel_normals::VoxelNormalCache,
    object_pipeline: wgpu::RenderPipeline,
    object_inside_pipeline: wgpu::RenderPipeline,
    debris_pipeline: wgpu::RenderPipeline,
    debris_resolve: DebrisResolve,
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
    bound_shadow_generation: u64,
    uniforms: wgpu::Buffer,
    materials: wgpu::Buffer,
    flags: wgpu::Buffer,
    flag_words: Vec<u32>,
    height_view: wgpu::TextureView,
    terrain: [f32; 4],
    generator: [u32; 4],
    /// Lipschitz constant of the height above the terrain field, for safe empty-space leaps.
    terrain_lipschitz: f32,
    feedback: wgpu::Buffer,
    feedback_readback: wgpu::Buffer,
    feedback_map: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    feedback_pending: bool,
    feedback_visible: Vec<u32>,
    focus: Vec3,
    instances: wgpu::Buffer,
    instance_count: u32,
    outside_count: u32,
    marker_count: u32,
    /// Ray-marched rock fragments: resident grids, their world boxes, and the instance range
    /// (after the markers) of those inside the view.
    debris_store: crate::debris_gpu::DebrisStore,
    debris_boxes: Vec<ObjectInstance>,
    debris_start: u32,
    debris_count: u32,
    debris_targets: Option<DebrisTargets>,
    objects: Vec<ObjectInstance>,
    models: Option<crate::model_gpu::ModelRenderer>,
    scene_shadows: crate::scene_shadows::SceneShadows,
    viewmodel_shadows: crate::scene_shadows::SceneShadows,
    player_group: wgpu::BindGroup,
    viewmodel_uniforms: wgpu::Buffer,
    viewmodel_group: wgpu::BindGroup,
    /// Sun depth map of the model triangles: buildings and models cast shadows from their real shape.
    pub model_shadows: bool,
    /// Models reflect the voxel world (frame.helmet.z); off keeps the plain direct + ambient shading.
    pub reflections: bool,
    pub reflection_quality: LightingQuality,
    pub indirect_quality: LightingQuality,
    vortices: Option<crate::vortex::VortexRenderer>,
    vortex_inputs: Vec<crate::VacuumVortex>,
    vortex_settings: crate::VortexSettings,
    /// Maximum distance to object bounds, in world voxels.
    pub object_draw_radius: f32,
    pub model_pbr: crate::ModelPbrSettings,
    /// Sample glTF materials on a half-voxel world lattice.
    pub model_texel_splatting: bool,
    objects_dirty: bool,
    object_view: Option<[f32; 20]>,
    feedback_frame: u32,
    targets: Option<Targets>,
    timer: Option<GpuTimer>,
    /// Diagnostic GPU timers, extra timing passes and timestamp readback. Off by default;
    /// rendering output and the Cached Progressive budget do not depend on it.
    profiling: bool,
    pub track_frame_time: bool,
    /// Benchmarks read timestamps after waiting for the GPU instead of through the async queue.
    pub blocking_timer_readback: bool,
    frame_stats: RenderFrameStats,
    sample_budget: SampleBudget,
    sample_cursor: u32,
    last_samples_seeded: bool,
    sample_object_reference: Vec<ObjectInstance>,
    gpu_world: GpuWorld,
    center: Vec3,
    radius: f32,
    world_visible: bool,
    /// The camera is inside solid material: the world is not traced at all (see [`Self::sync`]).
    camera_in_solid: bool,
    /// Debug X-ray requested by the game (F7 fly mode): inside solid material the world is still
    /// traced and primary rays pass through the start volume to the caves behind it.
    xray_requested: bool,
    particles: wgpu::Buffer,
    flight_version: u64,
    particle_count: u32,
    particle_cubes: u32,
    particle_ball_draws: Vec<(u32, std::ops::Range<u32>)>,
    flight_candidates: Vec<GpuFlight>,
    drawn_flights: Vec<GpuFlight>,
    particle_scratch: Vec<GpuFlight>,
    /// Internal resolution of the world and object passes relative to the output, 0.25..1.
    /// Raymarching cost scales with pixel count; composite upsamples to the output size.
    pub render_scale: f32,
    /// Progressive world tracing: block edge 2 or 4 traces one pixel per block each frame;
    /// 1 traces every pixel. A still view converges to the full image after edgeР В Р’В Р вЂ™Р’В Р В Р вЂ Р В РІР‚С™Р Р†РІР‚С›РЎС›Р В Р’В Р вЂ™Р’В Р В Р вЂ Р В РІР‚С™Р вЂ™Р’В  frames.
    /// [`PROGRESSIVE_SAMPLES`] traces a GPU-budgeted batch of pixels each frame and averages
    /// successive sweeps while the view stays still.
    pub progressive: u32,
    /// Sun shadow quality, regardless of resolution or progressive mode.
    pub shadows: ShadowMode,
    /// Debug view of primary ray classes and traversal cost instead of the shaded world.
    pub ray_cost: bool,
    /// Benchmark mode: trace only resident voxels, without far field, clipmaps or smoothed
    /// shading, so tracers that differ in LOD handling can be compared on the same geometry.
    pub exact_voxels: bool,
    /// Benchmark isolation: face normals, constant AO and plain material colours, so the
    /// trace and shadow passes can be timed without the cost of surface shading.
    pub flat_shading: bool,
    /// Minimal stone variation and volumetric ice (off on Low). Glowing ore is always on.
    pub material_detail: bool,
    /// Smoothness Quality "Screen": blur the lighting normal of voxel surfaces in screen space. Only
    /// the cached tracer (the default) has the per-pixel hit records the blur reads.
    pub screen_smoothing: bool,
    /// Optional sparse octree traversal; independent of quality presets.
    pub svo: bool,
    /// Diagnostic material HashDAG; independent of presets and the HW/SW tracer.
    pub hashdag: bool,
    /// Tracer of the voxel world. `Rt` needs a device created with ray query;
    /// until its self-test passes the frame is drawn by the DDA.
    pub render_mode: crate::rt::RenderMode,
    /// Regions the ray tracing mirror may rebuild per frame; `usize::MAX` removes the limit.
    pub rt_build_budget: usize,
    synced_rt_mode: crate::rt::RenderMode,
    parked_rt: crate::rt::RtSlot,
    /// Blocks per region axis in the acceleration structure: 1 (a BLAS per 32Р В Р’В Р вЂ™Р’В Р В Р вЂ Р В РІР‚С™Р Р†РІР‚С›РЎС›Р В Р’В Р В Р вЂ№Р В Р вЂ Р В РІР‚С™Р Р†Р вЂљРЎС™ region), 2 or 4.
    /// Read when the ray tracing path starts.
    pub rt_split: u32,
    rt: crate::rt::RtSlot,
    rt_drawn: bool,
    /// Full-resolution surfaces and independently accumulated sun visibility for Samples.
    /// The legacy sparse colour path remains only for diagnostic comparisons.
    pub samples_split_lighting: bool,
    /// Additional light dust; never replaces opaque voxel flights.
    pub dust: bool,
    pub fog_distance_m: f32,
    pub fog_density: f32,
    /// Strength of the bloom glow added before tone mapping; 0 skips the bloom passes.
    pub bloom_strength: f32,
    /// Darkening of the image corners, 0..1.
    pub vignette: f32,
    /// Colour saturation after tone mapping; 1 leaves colours as they are.
    pub saturation: f32,
    /// Contrast around mid-grey after tone mapping; 1 is neutral.
    pub contrast: f32,
    /// Fog in-scatter gated by sky access along the ray: light columns at cave mouths.
    pub light_shafts: bool,
    /// Procedural sunlit dust motes near the camera.
    pub dust_motes: bool,
    pub fog_color: [f32; 3],
    /// Sky-only galactic haze and cool lunar colour grade.
    pub space_haze: f32,
    pub lunar_tint: f32,
    cave_stream_fog: CaveStreamFog,
    /// Faint ambient floor inside caves, linear; set from the F2 "Cave Light" slider.
    /// Volumetric sky and lamp light on the brick grid is always on.
    pub cave_ambient: f32,
    /// Moving light sources (player glow, flashlight): off, brick-snapped or exact position.
    pub dynamic_light: crate::dynamic_light::DynamicLight,
    /// The exact-position light path works on this backend; when false, High acts as Low.
    pub subvoxel_light: bool,
    light: LightRuntime,
    /// Voxel detail: largest voxel LOD cell on screen, pixels (1 = every voxel down to a pixel).
    pub voxel_lod_pixels: f32,
    /// Exact-voxel range, voxels: makes `voxel_lod_pixels` a factor relative to the cell size that
    /// ends level 0 there, whatever the resolution and FOV. `None`: `voxel_lod_pixels` is absolute.
    pub voxel_distance_voxels: Option<f32>,
    range_overrides: RangeOverrides,
    /// `pixel_angle * lod_pixels` of the last frame: the one scale behind every LOD range.
    last_lod_scale: f32,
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

/// Finest accepted voxel LOD cell, screen pixels: cells down to half a pixel are kept.
pub const MIN_VOXEL_LOD_PIXELS: f32 = 0.25;
/// Absolute draw ranges set by the user, voxels; `None` derives the value from the voxel detail and
/// distance multiplier. The voxel LOD ladder has one free scale (level `L` cells start at
/// `2^L / scale`), so `exact`, `near_lod` and `far_lod` all set that scale; the first one given wins in
/// this order. `streaming` caps the adaptive stream range, `shadow` caps the object shadow reach.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RangeOverrides {
    pub exact: Option<f32>,
    pub near_lod: Option<f32>,
    pub far_lod: Option<f32>,
    pub shadow: Option<f32>,
    pub streaming: Option<f32>,
}

/// Ranges in force during the last rendered frame, voxels from the camera.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RangeReport {
    /// Exact voxels (level 0) end here.
    pub exact: f32,
    /// Cells under 8 voxels (levels 1..2) end here.
    pub near_lod: f32,
    /// Graded cells end here; beyond it every cell is level 5 (32 voxels).
    pub far_lod: f32,
    pub object_draw: f32,
    pub shadow: f32,
    /// Adaptive range of exact-region streaming.
    pub streaming: f32,
}

/// Coarsest accepted voxel LOD cell, screen pixels (also the shader clamp in `lod_pixels`).
pub const MAX_VOXEL_LOD_PIXELS: f32 = 16.0;
/// Static detail ceiling: exact 1-voxel cells end at this share of the planet radius, whatever the
/// Voxel Detail setting says. Clamped to `EXACT_RANGE_MIN..=EXACT_RANGE_MAX` voxels (0.1 m each).
const EXACT_RANGE_RADIUS_FRACTION: f32 = 0.2;
const EXACT_RANGE_MIN: f32 = 1200.0;
const EXACT_RANGE_MAX: f32 = 3000.0;
/// Camera height above the surface, in planet radii, where the orbital coarsening starts and
/// where it reaches `ORBIT_COARSEN` times the cell size.
const ORBIT_START_RADII: f32 = 0.25;
const ORBIT_FULL_RADII: f32 = 1.5;
const ORBIT_COARSEN: f32 = 4.0;

/// Lowest accepted `render_scale`; below it the upsampled image loses voxel-scale shapes.
pub const MIN_RENDER_SCALE: f32 = 0.25;

impl VoxelRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        world: &VoxelWorld,
    ) -> Self {
        Self::new_cached(device, queue, format, world, None)
    }

    pub(crate) fn compile_base_pipelines(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        cache_ref: Option<&wgpu::PipelineCache>,
        stage_done: impl Fn(u8),
    ) -> BasePipelines {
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
            storage(14, stages),
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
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
        for binding in [15, 16] {
            layout_entries.push(wgpu::BindGroupLayoutEntry {
                binding, visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false, min_binding_size: None }, count: None,
            });
        }
        let source_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clipmap source world"),
            entries: &layout_entries,
        });
        // Lighting reads immutable pages; the source layout writes them during precomputation.
        layout_entries.iter_mut().find(|entry| entry.binding == 15).unwrap().ty = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None,
        };

        layout_entries.extend([
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            storage(11, wgpu::ShaderStages::VERTEX),
            wgpu::BindGroupLayoutEntry {
                binding: 12, visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 13, visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false, min_binding_size: None }, count: None,
            },
        ]);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxel layout"),
            entries: &layout_entries,
        });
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None,
                },
                // Bloom glow (mip 0 of the bloom chain) and its filtering sampler.
                wgpu::BindGroupLayoutEntry {
                    binding: 4, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None,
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

        let common = crate::shader_src::COMMON;
        let module = |label: &str, pass: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: crate::shader_src::wgsl(&format!("const BUILDING_GRID_INV: f32 = {:?};\n{common}\n{pass}",
                        vi_core::units::BUILDING_BLOCK_VOXELS.recip(),
                    )),
            })
        };
        let base_world_pass = include_str!("shaders/world.wgsl");
        let base_common = common.to_owned();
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

        stage_done(1);
        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let composite_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("composite pipeline layout"),
                bind_group_layouts: &[Some(&layout), Some(&composite_layout)],
                immediate_size: 0,
            });
        let depth_state = |compare| {
            Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(compare),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            })
        };
        let hdr_target = [Some(wgpu::ColorTargetState {
            format: HDR_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];

        let compile_background = |label: &'static str, entry: &'static str| {
            device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
                multiview_mask: None,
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
                    entry_point: Some(entry),
                    targets: &hdr_target,
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: depth_state(wgpu::CompareFunction::Always),
                multisample: Default::default(),
                cache: cache_ref,
            })
        };
        use crate::shader_cache::startup_join;
        let world_pipeline_started = std::time::Instant::now();
        let (sky_pipeline, world_pipeline) = startup_join(
            || compile_background("sky background", "fs_sky"),
            || compile_background("world pass", "fs_world_fast"),
        );
        log::info!(
            "renderer startup: base world pipeline ready in {:.2}s",
            world_pipeline_started.elapsed().as_secs_f32()
        );

        stage_done(2);
        let fill_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("progressive fill layout"),
            bind_group_layouts: &[Some(&layout), Some(&fill_layout)],
            immediate_size: 0,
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
            bind_group_layouts: &[Some(&layout), Some(&smoke_layout)],
            immediate_size: 0,
        });

        let (object_inside_pipeline, object_pipeline) = startup_join(
            || make_object_pipeline(device, &object_shader, &scene_layout,
                "vs_object_inside", "fs_object_fast", None, cache_ref),
            || make_object_pipeline(device, &object_shader, &scene_layout,
                "vs_object", "fs_object_fast", Some(wgpu::Face::Back), cache_ref),
        );
        let debris_pipeline = make_object_pipeline(device, &object_shader, &scene_layout,
            "vs_debris", "fs_debris_fast", None, cache_ref);
        let debris_resolve = {
            let surface_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("debris surface"),
                entries: &[0, 1].map(|binding| wgpu::BindGroupLayoutEntry {
                    binding, visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2, multisampled: false,
                    },
                    count: None,
                }),
            });
            let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("debris lighting"),
                bind_group_layouts: &[Some(&layout), Some(&surface_layout)],
                immediate_size: 0,
            });
            DebrisResolve {
                layout: surface_layout,
                pipeline: make_object_pipeline(device, &object_shader, &resolve_layout,
                    "vs_debris", "fs_debris_resolve", None, cache_ref),
            }
        };
        let (marker_visible_pipeline, marker_occluded_pipeline) = startup_join(
            || make_object_pipeline(device, &object_shader, &scene_layout, "vs_object_inside", "fs_marker_visible", None, cache_ref),
            || make_object_pipeline(device, &object_shader, &scene_layout, "vs_object_inside", "fs_marker_occluded", None, cache_ref),
        );
        let particle_pipeline = make_particle_pipeline(device, &particle_shader, &scene_layout, "fs_particle_fast", cache_ref);
        let scene_object_shader = object_shader;
        let scene_particle_shader = particle_shader;
        let composite_pipeline = device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
            multiview_mask: None,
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
            cache: cache_ref,
        });
        let history_seed_shader = module("full-resolution history seed", include_str!("shaders/history_seed.wgsl"));
        let history_seed_pipeline = Self::make_world_mode_pipeline(
            device, &history_seed_shader, &composite_pipeline_layout, "full-resolution history seed",
            "vs_fullscreen", "fs_history_seed", &Self::history_targets(None), None, cache_ref,
        );

        stage_done(3);
        let (clipmap_pipeline, normal_pipelines) = startup_join(
            || Clipmaps::compile(device, &source_layout, cache_ref),
            || crate::voxel_normals::VoxelNormalCache::compile(device, &source_layout, cache_ref),
        );
        stage_done(4);
        BasePipelines { source_layout, clipmap_pipeline, normal_pipelines, layout, composite_layout, fill_layout, scene_layout, fill_pipeline_layout, smoke_layout, smoke_pipeline_layout, world_shader, scene_object_shader, scene_particle_shader, sky_pipeline, world_pipeline, object_inside_pipeline, object_pipeline, debris_pipeline, debris_resolve, marker_visible_pipeline, marker_occluded_pipeline, particle_pipeline, composite_pipeline, history_seed_pipeline }
    }

    pub fn new_cached(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        world: &VoxelWorld,
        pipeline_cache: Option<std::sync::Arc<crate::ShaderCache>>,
    ) -> Self {
        let renderer_startup = std::time::Instant::now();
        let gpu_world_started = std::time::Instant::now();
        let gpu_world = GpuWorld::new(device, queue, world);
        log::info!(
            "renderer startup: voxel GPU buffers ready in {:.2}s",
            gpu_world_started.elapsed().as_secs_f32()
        );
        let (height_view, terrain) = create_height_texture(device, queue, world);
        let (core_radius, hole_cell, hole_probability, seed) = world.generator().core_cave_parameters();
        let generator = [core_radius.to_bits(), hole_cell.to_bits(), hole_probability.to_bits(), seed];
        let slope = world.generator().terrain_slope_bound();
        let terrain_lipschitz = (1.0 + slope * slope).sqrt();
        log::info!("terrain slope bound {slope:.2}, height Lipschitz constant {terrain_lipschitz:.2}");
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
        let viewmodel_uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("first-person frame uniforms"),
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

        let BasePipelines { source_layout, clipmap_pipeline, normal_pipelines, layout, composite_layout, fill_layout, scene_layout, fill_pipeline_layout, smoke_layout, smoke_pipeline_layout, world_shader, scene_object_shader, scene_particle_shader, sky_pipeline, world_pipeline, object_inside_pipeline, object_pipeline, debris_pipeline, debris_resolve, marker_visible_pipeline, marker_occluded_pipeline, particle_pipeline, composite_pipeline, history_seed_pipeline } = match &pipeline_cache {
            Some(cache) => cache.base_pipelines(device, format),
            None => Self::compile_base_pipelines(device, format, None, |_| {}),
        };
        let lighting_layouts = LightLayouts::new(device, &layout);
        let object_shader = scene_object_shader.clone();
        let particle_shader = scene_particle_shader.clone();
        let clipmaps_started = std::time::Instant::now();
        let clipmaps = Clipmaps::new(device, clipmap_pipeline);
        log::info!(
            "renderer startup: clipmap resources ready in {:.2}s",
            clipmaps_started.elapsed().as_secs_f32()
        );
        let pending_scene_pipelines = {
            let pipeline_cache = pipeline_cache.clone();
            let device = device.clone();
            let scene_layout = scene_layout.clone();
            let (sender, receiver) = std::sync::mpsc::channel();
            match crate::spawn_pipeline("scene-shadow-pipelines", move || {
                let compile = || {
                    let cache_ref = pipeline_cache.as_ref().and_then(|cache| cache.pipeline.as_ref());
                    let _stage = crate::ShaderCache::stage(&pipeline_cache, "shadowed buildings and flights");
                    Self::compile_shadowed_scene(&device, &object_shader, &scene_layout, &particle_shader, cache_ref)
                };
                let pipelines = match &pipeline_cache {
                    Some(cache) => cache.shadowed_scene.get_or_init(compile).clone(),
                    None => compile(),
                };
                let _ = sender.send(pipelines);
            }) {
                Ok(_) => Some(receiver),
                Err(error) => { log::warn!("could not prepare scene shadows: {error}"); None }
            }
        };

        let scene_shadows = crate::scene_shadows::SceneShadows::new(device);
        let viewmodel_shadows = crate::scene_shadows::SceneShadows::new(device);
        let normals = crate::voxel_normals::VoxelNormalCache::new(device, normal_pipelines);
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
            None,
         &normals);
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
            Some(&clipmaps),
            Some(&scene_shadows),
         &normals);
        let player_group = Self::make_bind_group(device, &layout, &uniforms, &gpu_world,
            &materials, &flags, &feedback, &height_view, Some(&particles), Some(&clipmaps), Some(&viewmodel_shadows), &normals);
        let viewmodel_group = Self::make_bind_group(device, &layout, &viewmodel_uniforms, &gpu_world,
            &materials, &flags, &feedback, &height_view, Some(&particles), Some(&clipmaps), Some(&viewmodel_shadows), &normals);
        log::info!(
            "renderer startup: renderer construction took {:.2}s",
            renderer_startup.elapsed().as_secs_f32()
        );
        let bloom_pipelines = pipeline_cache.as_ref().and_then(|cache| cache.bloom.get()).cloned();
        Self {
            bloom_pipelines,
            cached_renderer: None, gi: false, defer_unready_effects: false, startup_base_only: false, hvic: true, taa: false, taa_state: None,
            clipmaps,

            sky_pipeline,
            source_layout,
            source_group,
            world_pipeline,
            full_world_pipeline: pipeline_cache.as_ref().and_then(|registry| registry.full_world.get()).cloned(),
            #[cfg(test)]
            reference_world_pipeline: None,
            dda_frame: None,
            dda_capable: crate::rt::DdaFrame::capable(device),
            dda_resolution_supported: true,
            dda_required_fallback: false,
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
            world_shader,
            pipeline_cache,
            upload_prep: UploadPrepTimes::default(),
            scene_pipeline_layout: scene_layout,
            fill_pipeline_layout,
            cached_traces: Default::default(),
            pending_mode_pipelines: None,
            fill_layout,
            wire_pipelines: None,
            wireframe: false,
            surface_grid: false,
            normals_debug: false,
            structure_debug: 0,
            light_debug: 0,
            hvic_debug: false,
            normals,
            object_pipeline,
            object_inside_pipeline,
            debris_pipeline,
            debris_resolve,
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
            bound_shadow_generation: 0,
            uniforms,
            materials,
            flags,
            flag_words,
            height_view,
            terrain,
            generator,
            terrain_lipschitz,
            feedback,
            feedback_readback,
            feedback_map: None,
            feedback_pending: false,
            feedback_visible: Vec::new(),
            focus: world.center(),
            instances,
            instance_count: 0,
            outside_count: 0,
            marker_count: 0,
            debris_store: Default::default(),
            debris_boxes: Vec::new(),
            debris_start: 0,
            debris_count: 0,
            debris_targets: None,
            objects: Vec::new(),
            models: None,
            scene_shadows,
            viewmodel_shadows,
            player_group,
            viewmodel_uniforms,
            viewmodel_group,
            model_shadows: true,
            reflections: false,
            reflection_quality: LightingQuality::default(),
            indirect_quality: LightingQuality::default(),
            cave_ambient: DEFAULT_CAVE_AMBIENT,
            dynamic_light: Default::default(),
            subvoxel_light: true,
            light: LightRuntime::new(world),
            vortices: None,
            vortex_inputs: Vec::new(),
            vortex_settings: Default::default(),
            model_pbr: Default::default(),
            model_texel_splatting: false,
            object_draw_radius: 64.0 * vi_core::units::VOXELS_PER_METRE,
            objects_dirty: true,
            object_view: None,
            feedback_frame: 0,
            targets: None,
            timer: GpuTimer::new(device, queue),
            profiling: false,
            track_frame_time: false,
            blocking_timer_readback: false,
            frame_stats: RenderFrameStats::default(),
            sample_budget: SampleBudget::new(device, TIMESTAMPS),
            sample_cursor: 0,
            last_samples_seeded: false,
            sample_object_reference: Vec::new(),
            gpu_world,
            center: world.center(),
            radius: world.radius(),
            world_visible: true,
            camera_in_solid: false,
            xray_requested: false,
            render_scale: 1.0,
            progressive: 1,
            shadows: ShadowMode::Hard,
            ray_cost: false,
            exact_voxels: false,
            flat_shading: false,
            material_detail: false,
            screen_smoothing: false,
            svo: false,
            hashdag: false,
            render_mode: crate::rt::RenderMode::Standard,
            rt_build_budget: 64,
            synced_rt_mode: crate::rt::RenderMode::Standard,
            parked_rt: crate::rt::RtSlot::Idle,
            rt_split: 1,
            rt: crate::rt::RtSlot::Idle,
            rt_drawn: false,
            samples_split_lighting: true,
            dust: true,
            fog_distance_m: moon_fog_distance_m(world.radius()),
            fog_density: DEFAULT_FOG_DENSITY,
            bloom_strength: DEFAULT_BLOOM_STRENGTH,
            vignette: DEFAULT_VIGNETTE,
            saturation: DEFAULT_SATURATION,
            contrast: DEFAULT_CONTRAST,
            light_shafts: true,
            dust_motes: true,
            fog_color: DEFAULT_FOG_COLOR,
            space_haze: 1.0,
            lunar_tint: 0.85,
            cave_stream_fog: CaveStreamFog::default(),
            voxel_lod_pixels: 1.0,
            voxel_distance_voxels: None,
            range_overrides: RangeOverrides::default(),
            last_lod_scale: 0.0,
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
            particle_cubes: 0,
            particle_ball_draws: Vec::new(),
            flight_candidates: Vec::new(),
            drawn_flights: Vec::new(),
            particle_scratch: Vec::new(),
        }
    }

    /// Triangle-wireframe scene pipelines; shared by the lazy path and start-up precompilation.
    pub(crate) fn compile_wireframe(
        device: &wgpu::Device, object_shader: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout,
        particle_shader: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>,
    ) -> WireframePipelines {
        WireframePipelines {
            scene: ScenePipelines {
                objects: make_object_pipeline(device, object_shader, layout,
                    "vs_object", "fs_object_wire", Some(wgpu::Face::Back), cache),
                inside: make_object_pipeline(device, object_shader, layout,
                    "vs_object_inside", "fs_object_wire", None, cache),
                debris: make_object_pipeline(device, object_shader, layout,
                    "vs_debris", "fs_debris_wire", None, cache),
                particles: make_particle_pipeline(device, particle_shader, layout,
                    "fs_particle_wire", cache),
            },
        }
    }

    /// Shadowed buildings, flights and particles of the standard scene pass.
    pub(crate) fn compile_shadowed_scene(
        device: &wgpu::Device, object_shader: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout,
        particle_shader: &wgpu::ShaderModule, cache: Option<&wgpu::PipelineCache>,
    ) -> ScenePipelines {
        ScenePipelines {
            inside: make_object_pipeline(device, object_shader, layout,
                "vs_object_inside", "fs_object", None, cache),
            objects: make_object_pipeline(device, object_shader, layout,
                "vs_object", "fs_object", Some(wgpu::Face::Back), cache),
            debris: make_object_pipeline(device, object_shader, layout,
                "vs_debris", "fs_debris", None, cache),
            particles: make_particle_pipeline(device, particle_shader, layout, "fs_particle", cache),
        }
    }

    /// Single-pass world pipeline used when progressive rendering is off.
    pub(crate) fn compile_full_world(
        device: &wgpu::Device, layout: &wgpu::BindGroupLayout,
        cache: Option<&wgpu::PipelineCache>,
    ) -> crate::rt::DdaPipelines {
        crate::rt::DdaFrame::compile(device, layout, &Self::hdr_targets(),
            Some(depth_state(wgpu::CompareFunction::Always)), cache)
    }

    /// Dust and smoke particles drawn over the HDR scene.
    pub(crate) fn compile_smoke(
        device: &wgpu::Device, particle_shader: &wgpu::ShaderModule, smoke_layout: &wgpu::PipelineLayout,
        cache: Option<&wgpu::PipelineCache>,
    ) -> wgpu::RenderPipeline {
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
        device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
            multiview_mask: None,
            label: Some("smoke"), layout: Some(smoke_layout),
            vertex: wgpu::VertexState { module: particle_shader, entry_point: Some("vs_smoke"), buffers: &[],
                compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: particle_shader, entry_point: Some("fs_smoke"),
                targets: &[Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default() }),
            primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Front), ..Default::default() },
            depth_stencil: None, multisample: Default::default(), cache,
        })
    }

    /// Exhaustive pipeline warmup used by explicit profiling/cache generation.
    pub(crate) fn precompile_scene_variants(
        device: &wgpu::Device, registry: &std::sync::Arc<crate::ShaderCache>, base: &BasePipelines, step: &(dyn Fn() + Sync),
    ) {
        Self::precompile_scene_variants_impl(device, registry, base, true, true, true, true, true, step);
    }

    /// The normal startup path warms only passes required by the selected settings.
    /// Keep five progress groups to match ShaderCache's stage totals.
    pub(crate) fn precompile_selected_scene_variants(
        device: &wgpu::Device, registry: &std::sync::Arc<crate::ShaderCache>, base: &BasePipelines,
        standard: bool, dust: bool, taa: bool, bloom: bool, step: &(dyn Fn() + Sync),
    ) {
        Self::precompile_scene_variants_impl(device, registry, base, standard, dust, taa, bloom, false, step);
    }

    fn precompile_scene_variants_impl(
        device: &wgpu::Device, registry: &std::sync::Arc<crate::ShaderCache>, base: &BasePipelines,
        standard: bool, dust: bool, taa: bool, bloom: bool, exhaustive: bool, step: &(dyn Fn() + Sync),
    ) {
        let cache = registry.pipeline.as_ref();
        let world = || {
            if standard && crate::rt::DdaFrame::capable(device) {
                registry.full_world.get_or_init(|| Self::compile_full_world(device, &base.layout, cache));
            }
        };
        let smoke = || {
            if dust {
                registry.smoke.get_or_init(|| Self::compile_smoke(device, &base.scene_particle_shader, &base.smoke_pipeline_layout, cache));
            }
            step();
        };
        let objects = || {
            if exhaustive {
                registry.wireframe.get_or_init(|| Self::compile_wireframe(
                    device, &base.scene_object_shader, &base.scene_layout, &base.scene_particle_shader, cache));
            }
            step();
            registry.shadowed_scene.get_or_init(|| Self::compile_shadowed_scene(
                device, &base.scene_object_shader, &base.scene_layout, &base.scene_particle_shader, cache));
            step();
        };
        let effects = || {
            if taa {
                registry.taa.get_or_init(|| crate::taa::Taa::compile(device, cache));
            }
            if bloom {
                registry.bloom.get_or_init(|| crate::bloom::BloomPipelines::compile(device, cache));
            }
            step();
            if exhaustive { drop(crate::vortex::VortexRenderer::new(device, Some(registry))); }
            step();
        };
        use crate::shader_cache::startup_join;
        startup_join(|| startup_join(world, smoke), || startup_join(objects, effects));
        registry.save();
    }

    fn prepare_wireframe(&mut self, device: &wgpu::Device) {
        if !self.wireframe || self.wire_pipelines.is_some() { return; }
        let cache = self.pipeline_cache.as_ref().and_then(|c| c.pipeline.as_ref());
        let compile = || Self::compile_wireframe(device, &self.object_shader, &self.scene_pipeline_layout, &self.particle_shader, cache);
        self.wire_pipelines = Some(match &self.pipeline_cache {
            Some(registry) => registry.wireframe.get_or_init(compile).clone(),
            None => compile(),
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
        cache: Option<&wgpu::PipelineCache>,
    ) -> wgpu::RenderPipeline {
        let constants = [
            ("EVALUATE_SHADOWS", if fragment_entry == "fs_world_geometry" { 0.0 } else { 1.0 }),
        ];
        device.create_render_pipeline_gated(&wgpu::RenderPipelineDescriptor {
            multiview_mask: None,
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
        if let Some(pipeline) = &pipelines.geometry_world { self.cached_traces.geometry = Some(pipeline.clone()); }
        if let Some(pipelines) = pipelines.geometry_scene { self.geometry_scene = Some(pipelines); }
        self.smoke_pipeline = pipelines.smoke.or(self.smoke_pipeline.take());
        self.light_trace_pipeline = pipelines.light_trace.or(self.light_trace_pipeline.take());
        self.light_history_pipeline = pipelines.light_history.or(self.light_history_pipeline.take());
        self.light_compose_pipeline = pipelines.light_compose.or(self.light_compose_pipeline.take());
        if let Some(pipelines) = pipelines.sample_scene { self.sample_scene = Some(pipelines); }
        let cache = &mut self.cached_traces;
        if let Some(pipeline) = &pipelines.samples { cache.samples = Some(pipeline.clone()); }
        if let Some(pipeline) = &pipelines.progressive { cache.progressive = Some(pipeline.clone()); }
        if let Some(pipeline) = &pipelines.direct { cache.direct = Some(pipeline.clone()); }
                self.full_world_pipeline = pipelines.full_world.or(self.full_world_pipeline.take());
        self.world_progressive_pipeline = pipelines.progressive.or(self.world_progressive_pipeline.take());
        self.world_direct_pipeline = pipelines.direct.or(self.world_direct_pipeline.take());
        self.world_samples_pipeline = pipelines.samples.or(self.world_samples_pipeline.take());
        self.world_samples_merge_pipeline = pipelines.samples_merge.or(self.world_samples_merge_pipeline.take());
        self.world_merge_pipeline = pipelines.merge.or(self.world_merge_pipeline.take());
        self.world_fill_pipeline = pipelines.fill.or(self.world_fill_pipeline.take());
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
        if self.startup_base_only { return; }
        // User-facing progressive modes now use the intersection cache. Keep legacy
        // pipeline code isolated for old captures, never prepare it for live rendering.
        let want_full_world = self.wants_full_world();
        let mode = self.progressive;
        self.progressive = 1;
        self.prepare_standard_pipelines(device, want_full_world);
        self.progressive = mode;
    }

    // During RT or cached compilation the lightweight preview is sufficient; only request
    // standard DDA when that is the selected mode or a known fallback is needed.
    fn wants_full_world(&self) -> bool {
        if self.startup_base_only { return false; }
        if !self.dda_capable || !self.world_visible || self.wireframe || self.ray_cost || self.structure_debug != 0 { return false; }
        if self.dda_required_fallback || self.normals_debug || xray_active(self.xray_requested, self.camera_in_solid) { return true; }
        match self.render_mode {
            crate::rt::RenderMode::Rt => self.rt.failed() && self.progressive == 1 && !self.gi && !self.hvic_debug,
            crate::rt::RenderMode::Dda => self.progressive == 1 && !self.gi && !self.hvic_debug,
            crate::rt::RenderMode::Standard => self.progressive == 1 && !self.gi && !self.hvic_debug,
        }
    }

    fn prepare_standard_pipelines(&mut self, device: &wgpu::Device, want_full_world: bool) {
        if !self.world_visible || self.pending_mode_pipelines.is_some() {
            return;
        }
        let old_samples = self.progressive == PROGRESSIVE_SAMPLES && !self.samples_split_lighting;
        let sample_scene = old_samples && self.sample_scene.is_none();
        let cached = &self.cached_traces;
        let split = self.progressive == PROGRESSIVE_SAMPLES && self.samples_split_lighting;
        let split_world = split && cached.geometry.is_none();
        let split_lighting = split && (self.light_trace_pipeline.is_none()
            || self.light_history_pipeline.is_none() || self.light_compose_pipeline.is_none());
        let geometry_scene = split && self.geometry_scene.is_none();
        let smoke = self.dust && self.smoke_pipeline.is_none();
        if self.progressive == PROGRESSIVE_SAMPLES && cached.samples.is_some() {
            self.world_samples_pipeline = cached.samples.clone();
        }
        if self.progressive > 1 && cached.progressive.is_some() && cached.direct.is_some() {
            self.world_progressive_pipeline = cached.progressive.clone();
            self.world_direct_pipeline = cached.direct.clone();
        }
        let full_world = want_full_world && self.full_world_pipeline.is_none();
        let samples = self.progressive == PROGRESSIVE_SAMPLES && !split
            && (self.world_samples_pipeline.is_none()
                || self.world_samples_merge_pipeline.is_none()
                || self.world_fill_pipeline.is_none());
        let progressive = self.progressive > 1
            && (self.world_progressive_pipeline.is_none()
                || self.world_direct_pipeline.is_none()
                || self.world_merge_pipeline.is_none()
                || self.world_fill_pipeline.is_none());
        if !samples && !progressive && !full_world && !sample_scene
            && !split_world && !split_lighting && !geometry_scene && !smoke {
            return;
        }

        let device = device.clone();
        let pipeline_cache = self.pipeline_cache.clone();
        let base_shader = self.world_shader.clone();
        let world_layout = self.layout.clone();
        let lighting_layouts = self.lighting_layouts.clone();
        let scene_layout = self.scene_pipeline_layout.clone();
        let fill_layout = self.fill_pipeline_layout.clone();
        let object_shader = self.object_shader.clone();
        let particle_shader = self.particle_shader.clone();
        let smoke_layout = self.smoke_pipeline_layout.clone();
        let (sender, receiver) = std::sync::mpsc::channel();
        self.pending_mode_pipelines = Some(receiver);
        let variant = [full_world, samples, progressive, sample_scene, split_world, split_lighting, geometry_scene, smoke]
            .into_iter().enumerate().fold(0, |key, (index, enabled)| key | (u8::from(enabled) << index));
        let spawned = crate::spawn_pipeline("optional-render-pipelines", move || {
                let compile = || {
                    let cache_ref = pipeline_cache.as_ref().and_then(|cache| cache.pipeline.as_ref());
                    let shader = base_shader.clone();
                    let mut pipelines = PreparedModePipelines {
                        ..Default::default()
                    };

                    if full_world {
                        let _stage = crate::ShaderCache::stage(&pipeline_cache, "DDA split world");
                        let build = || Self::compile_full_world(&device, &world_layout, cache_ref);
                        pipelines.full_world = Some(match &pipeline_cache {
                            Some(registry) => registry.full_world.get_or_init(build).clone(),
                            None => build(),
                        });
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
                            debris: make_object_pipeline(&device, &object_shader, &scene_layout,
                                "vs_debris_samples", "fs_debris_samples", None, cache_ref),
                            particles: make_particle_pipeline(&device, &particle_shader, &scene_layout, "fs_particle_samples", cache_ref),
                        });
                    }
                    if smoke {
                        let _stage = crate::ShaderCache::stage(&pipeline_cache, "smoke");
                        let build = || Self::compile_smoke(&device, &particle_shader, &smoke_layout, cache_ref);
                        pipelines.smoke = Some(match &pipeline_cache {
                            Some(registry) => registry.smoke.get_or_init(build).clone(),
                            None => build(),
                        });
                    }
                    if split_world {
                        let _stage = crate::ShaderCache::stage(&pipeline_cache, "Samples surface buffers");
                        pipelines.geometry_world = Some(Self::make_world_mode_pipeline(
                            &device, &shader, &scene_layout, "samples surface buffers",
                            "vs_fullscreen", "fs_world_geometry", &sample_lighting::geometry_targets(),
                            Some(depth_state(wgpu::CompareFunction::Always)), cache_ref,
                        ));
                    }
                    if geometry_scene {
                        let _stage = crate::ShaderCache::stage(&pipeline_cache, "Samples surface buildings and flights");
                        pipelines.geometry_scene = Some(ScenePipelines {
                            inside: make_object_pipeline(&device, &object_shader, &scene_layout,
                                "vs_object_inside", "fs_object_geometry", None, cache_ref),
                            objects: make_object_pipeline(&device, &object_shader, &scene_layout,
                                "vs_object", "fs_object_geometry", Some(wgpu::Face::Back), cache_ref),
                            debris: make_object_pipeline(&device, &object_shader, &scene_layout,
                                "vs_debris", "fs_debris_geometry", None, cache_ref),
                            particles: make_particle_pipeline(&device, &particle_shader, &scene_layout, "fs_particle_geometry", cache_ref),
                        });
                    }
                    if split_lighting {
                        let _stage = crate::ShaderCache::stage(&pipeline_cache, "Samples lighting");
                        // Smooth shadows are selected by the frame flag, so one module serves both.
                        let module = create_world_shader_module(&device, "samples lighting",
                            crate::shader_src::COMMON, include_str!("shaders/sample_lighting.wgsl"));
                        let light = |label, layout, entry, format, depth| Self::make_world_mode_pipeline(
                            &device, &module, layout, label, "vs_fullscreen", entry,
                            &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                            depth, cache_ref,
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
                                cache_ref,
                        ));
                    }
                    pipelines
                };
                let pipelines = match &pipeline_cache {
                    Some(cache) => cache.mode_pipelines(variant, compile),
                    None => compile(),
                };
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
        clipmaps: Option<&Clipmaps>,
        scene_shadows: Option<&crate::scene_shadows::SceneShadows>,
        normals: &crate::voxel_normals::VoxelNormalCache,
    ) -> wgpu::BindGroup {
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 15, resource: normals.buffer().as_entire_binding() },
            wgpu::BindGroupEntry { binding: 16, resource: normals.control().as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: gpu_world.node_buf.as_entire_binding(),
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
                binding: 14,
                resource: gpu_world.lod_page_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(height_view),
            },
        ];
        if let Some(cache) = clipmaps {
            entries.push(wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(&cache.view),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::Sampler(&cache.sampler),
            });

        }
        if let Some(flights) = particles {
            entries.push(wgpu::BindGroupEntry {
                binding: 11,
                resource: flights.as_entire_binding(),
            });
        }
        if let Some(shadows) = scene_shadows {
            entries.push(wgpu::BindGroupEntry { binding: 12,
                resource: wgpu::BindingResource::TextureView(&shadows.view) });
            entries.push(wgpu::BindGroupEntry { binding: 13,
                resource: shadows.uniform.as_entire_binding() });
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
        let viewmodel_depth = texture("first-person depth", DEPTH_FORMAT, usage);
        let depth_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest depth"),
            ..Default::default()
        });
        let bloom = crate::bloom::BloomChain::new(device, size);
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
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&viewmodel_depth) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(bloom.result()) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(bloom.sampler()) },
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
            viewmodel_depth,
            composite_group,
            bloom,
            history_color,
            history_aux,
            fill_group,
            sample_color,
            sample_aux,
            sample_depth,
            merge_group,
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
    /// Propagates light for the bricks around the camera within a fixed CPU budget and uploads
    /// the changed slabs of the light window.
    fn sync_light(&mut self, queue: &wgpu::Queue, world: &mut VoxelWorld) {
        use vi_world::light::{brick_of_voxel, WorldLight};
        let dirty = world.drain_light_dirty();
        let far_dirty: Vec<(u32, u64)> = dirty.clone();
        let started = std::time::Instant::now();
        let light = &mut self.light;
        let center = brick_of_voxel(self.focus.floor().as_ivec3());
        light.field.recenter(center);
        let (lo, hi) = (light.field.origin(), light.field.origin() + IVec3::splat(LIGHT_WINDOW));
        let edge = vi_world::chunk::BRICKS_PER_AXIS;
        for (index, mask) in dirty {
            let region = world.chunk_coord(index as usize) * edge;
            if region.cmpge(hi).any() || (region + IVec3::splat(edge)).cmple(lo).any() {
                continue;
            }
            for b in 0..vi_world::BRICKS_PER_CHUNK as i32 {
                if mask >> b & 1 != 0 {
                    light.field.invalidate(region + IVec3::new(b % edge, b / edge % edge, b / (edge * edge)));
                }
            }
        }
        let mode = self.dynamic_light.effective(self.subvoxel_light);
        let emitters = mode.emitters(light.flashlight, center);
        light.field.set_emitters(&merge_emitters(emitters));
        light.field.set_green_emitters(&merge_emitters(light.extra_emitters.clone()));
        let source = WorldLight::new(world, light.top_radius);
        let budget = std::time::Duration::from_secs_f32(LIGHT_BUDGET_MS / 1000.0);
        let mut ops = 0;
        loop {
            let done = light.field.update(&source, LIGHT_OPS_STEP);
            ops += done;
            if done < LIGHT_OPS_STEP || started.elapsed() >= budget {
                break;
            }
        }
        let mut slabs = 0;
        for (z, samples) in slab_samples_parallel(&mut light.field) {
            let offset = LIGHT_BASE_VEC4 * 16 + (z * (LIGHT_WINDOW * LIGHT_WINDOW) as usize * 4) as u64;
            queue.write_buffer(&self.materials, offset, bytemuck::cast_slice(&samples));
            slabs += 1;
        }
        if slabs > 0 {
            note_upload(slabs * (LIGHT_WINDOW * LIGHT_WINDOW) as usize * 4);
        }
        // Far cascade: cells are regions, so a dirty region invalidates exactly one cell.
        let far_center = vi_world::light::region_of_voxel(self.focus.floor().as_ivec3());
        light.far.recenter(far_center);
        for (index, _) in &far_dirty {
            light.far.invalidate(world.chunk_coord(*index as usize));
        }
        let far_source = vi_world::light::RegionLight::new(world, light.top_radius);
        loop {
            let done = light.far.update(&far_source, LIGHT_OPS_STEP);
            ops += done;
            if done < LIGHT_OPS_STEP || started.elapsed() >= budget * 2 {
                break;
            }
        }
        let mut far_slabs = 0;
        for (z, samples) in slab_samples_parallel(&mut light.far) {
            let offset = LIGHT_FAR_BASE_VEC4 * 16 + (z * (FAR_LIGHT_WINDOW * FAR_LIGHT_WINDOW) as usize * 4) as u64;
            queue.write_buffer(&self.materials, offset, bytemuck::cast_slice(&samples));
            far_slabs += 1;
        }
        if far_slabs > 0 {
            note_upload(far_slabs * (FAR_LIGHT_WINDOW * FAR_LIGHT_WINDOW) as usize * 4);
        }
        light.synced = true;
        light.last_ops = ops;
        light.last_ms = started.elapsed().as_secs_f32() * 1000.0;
    }

    /// Fills the work ledger of the last sync: the mirror's per-reason counts plus RT and lighting.
    fn record_work_ledger(&mut self) {
        use crate::work_ledger::{StageWork, WorkReason};
        let mut ledger = self.gpu_world.stats.ledger;
        let rt = self.rt_build_stats();
        ledger.executed(WorkReason::Rt, rt.regions);
        ledger.deferred(WorkReason::Rt, rt.queued_left);
        ledger.executed(WorkReason::Lighting, self.light.last_ops as u32);
        let mirror = self.gpu_world.stats.ledger;
        let stages = &mut self.upload_prep.stages;
        stages.mirror = StageWork {
            executed: mirror.executed.total(), deferred: mirror.deferred.total(), cancelled: mirror.cancelled.total(),
        };
        stages.rt = StageWork { executed: rt.regions, deferred: rt.queued_left, cancelled: rt.removed };
        self.upload_prep.ledger = ledger;
    }

    /// Sky light (0..1) of the chunk around `position` (world voxels); `None` while the light
    /// window has not covered it yet. Feeds eye adaptation.
    pub fn sky_level_at(&self, position: Vec3) -> Option<f32> {
        if !self.light.synced { return None; }
        let cell = position.floor().as_ivec3();
        let level = self.light.field.sky(vi_world::light::brick_of_voxel(cell))?;
        Some(level as f32 / vi_world::light::MAX_LIGHT as f32)
    }

    /// Whether the near and far light cascades have no pending work (shader uses the sky probe otherwise).
    pub fn light_settled(&self) -> bool {
        self.light.field.is_settled() && self.light.far.is_settled()
    }

    /// CPU milliseconds and flood steps the light field spent in the last `sync`.
    pub fn light_stats(&self) -> (f32, usize) {
        (self.light.last_ms, self.light.last_ops)
    }

    pub fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &mut VoxelWorld) {
        let cpu_start = self.profiling.then(current_thread_cpu_ms).flatten();
        let mut lap = std::time::Instant::now();
        let mut mark = || {
            let elapsed = lap.elapsed().as_secs_f32() * 1000.0;
            lap = std::time::Instant::now();
            elapsed
        };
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
        if let Some(result) = self.feedback_map.as_ref().and_then(|rx| rx.try_recv().ok()) {
            if result.is_ok() {
                let data = self.feedback_readback.slice(..).get_mapped_range().unwrap();
                self.feedback_visible.clear();
                self.feedback_visible.extend(bytemuck::cast_slice::<u8, u32>(&data)
                    .iter()
                    .filter_map(|&v| v.checked_sub(1)));
                drop(data);
                self.feedback_readback.unmap();
                // One residency frame per feedback readback, so slow readbacks do not age demand.
                self.gpu_world.note_visible(&self.feedback_visible, self.focus);
            }
            self.feedback_map = None;
        }
        self.upload_prep.feedback_ms = mark();
        self.upload_prep.stages.feedback.executed = self.feedback_visible.len() as u32;
        world.set_stream_velocity(if crate::stream_plan::legacy() { glam::Vec3::ZERO } else { self.gpu_world.focus_velocity() });
        // Keep the last view's priority until the next asynchronous readback arrives.
        world.stream_visible(&self.feedback_visible, self.focus);
        self.upload_prep.world_stream_ms = mark();
        let stream = world.stream_stats();
        self.upload_prep.stream = stream;
        self.upload_prep.stages.stream = crate::work_ledger::StageWork {
            executed: stream.applied + stream.restored, deferred: stream.deferred, cancelled: stream.cancelled,
        };
        let part = std::time::Instant::now();
        self.sync_light(queue, world);
        self.upload_prep.light_ms = part.elapsed().as_secs_f32() * 1000.0;
        self.upload_prep.stages.light.executed = self.light.last_ops as u32;
        let part = std::time::Instant::now();
        // Before the voxel upload: the grid and the cubes must describe one tick.
        let flight_version = self.flight_version;
        self.sync_flights(queue, world);
        self.upload_prep.flights_ms = part.elapsed().as_secs_f32() * 1000.0;
        self.upload_prep.stages.flights.executed = u32::from(self.flight_version != flight_version);
        let backend_changed = self.hashdag != self.gpu_world.hashdag_enabled()
            || (self.svo && !self.hashdag) != self.gpu_world.svo_enabled();
        let mode_changed = self.synced_rt_mode != self.render_mode;
        if mode_changed {
            let previous = std::mem::replace(&mut self.rt, crate::rt::RtSlot::Idle);
            if self.synced_rt_mode == crate::rt::RenderMode::Rt {
                self.parked_rt = previous;
            }
            if self.render_mode == crate::rt::RenderMode::Rt {
                self.rt = std::mem::replace(&mut self.parked_rt, crate::rt::RtSlot::Idle);
            }
            self.synced_rt_mode = self.render_mode;
            self.rt_drawn = false;
        }
        if mode_changed || backend_changed {
            self.gpu_world.disable_rt_candidates();
        }
        self.gpu_world.set_backend(device, queue, world, self.svo, self.hashdag);
        self.gpu_world.set_focus(self.focus);
        self.gpu_world.sync(device, queue, world);
        if self.world_visible && !self.exact_voxels && self.fog_density > 0.0 {
            self.cave_stream_fog.sync(world, &self.gpu_world, self.focus, std::time::Instant::now());
        } else {
            self.cave_stream_fog.clear();
        }
        self.upload_prep.mirror_ms = mark();
        self.upload_prep.rt_queue_ms = 0.0;
        match self.render_mode {
            crate::rt::RenderMode::Rt => self.sync_rt(device, queue, world),
            _ => {}
        }
        self.upload_prep.rt_ms = mark();
        self.record_work_ledger();
        let inside = self.camera_cell_is_solid(world);
        if inside != self.camera_in_solid {
            let cell = self.focus.floor().as_ivec3();
            log::info!("camera inside a solid voxel: {inside} (cell {cell}, material {})", world.get(cell));
        }
        self.camera_in_solid = inside;
        let normals_resized = self.normals.resize(device);
        if self.gpu_world.generation != self.bound_generation || self.scene_shadows.generation != self.bound_shadow_generation || normals_resized {
            self.bound_shadow_generation = self.scene_shadows.generation;
            self.player_group = Self::make_bind_group(device, &self.layout, &self.uniforms, &self.gpu_world,
                &self.materials, &self.flags, &self.feedback, &self.height_view, Some(&self.particles),
                Some(&self.clipmaps), Some(&self.viewmodel_shadows), &self.normals);
            self.viewmodel_group = Self::make_bind_group(device, &self.layout, &self.viewmodel_uniforms, &self.gpu_world,
                &self.materials, &self.flags, &self.feedback, &self.height_view, Some(&self.particles),
                Some(&self.clipmaps), Some(&self.viewmodel_shadows), &self.normals);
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
                Some(&self.clipmaps),
                Some(&self.scene_shadows),
             &self.normals);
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
                None,
             &self.normals);
            self.bound_generation = self.gpu_world.generation;
        }
        self.upload_prep.bindings_ms = mark();
        self.upload_prep.render_thread_cpu_ms = cpu_start
            .zip(cpu_start.and_then(|_| current_thread_cpu_ms()))
            .map(|(start, end)| (end - start) as f32);
    }

    /// Where streaming and the camera-inside-a-voxel test look until the next `render` call. A frozen
    /// frame that syncs before its first render sets it, or the world centre (rock) would hide the world.
    pub fn set_focus(&mut self, position: Vec3) {
        self.focus = position;
    }

    /// Extra light sources in voxel coordinates, independent of player-light settings.
    pub fn set_extra_lights(&mut self, sources: &[(Vec3, u8)]) {
        self.light.extra_emitters = sources.iter().map(|&(position, level)|
            (vi_world::light::brick_of_voxel(position.floor().as_ivec3()), level.min(15))).collect();
    }

    /// Sets the absolute ranges; the stream cap applies at once, the rest on the next frame.
    pub fn set_range_overrides(&mut self, overrides: RangeOverrides) {
        self.range_overrides = overrides;
        self.gpu_world.set_stream_radius(overrides.streaming);
    }

    /// Radius that bounds object shadows, voxels.
    fn shadow_draw_radius(&self) -> f32 {
        self.range_overrides.shadow.filter(|r| *r > 0.0).map_or(self.object_draw_radius, |r| r.min(self.object_draw_radius))
    }

    /// Ranges of the last rendered frame; zeros before the first frame.
    pub fn range_report(&self) -> RangeReport {
        let scale = self.last_lod_scale;
        let at = |cells: f32| if scale > 0.0 { cells / scale } else { 0.0 };
        RangeReport {
            exact: at(2.0),
            near_lod: at(8.0),
            far_lod: at(32.0),
            object_draw: self.object_draw_radius,
            shadow: self.shadow_draw_radius(),
            streaming: self.gpu_world.stream_range(),
        }
    }

    /// Voxel LOD cell size the shaders use, screen pixels. The setting can only coarsen the planet's
    /// static ceiling (exact voxels end at a fixed range for the planet size, so extra detail
    /// beyond it is never drawn), and a view from far above the surface coarsens further: a
    /// whole planet in frame needs no region-scale detail.
    fn effective_lod_pixels(&self, camera: Vec3, pixel_angle: f32) -> f32 {
        let exact_range = (self.radius * EXACT_RANGE_RADIUS_FRACTION).clamp(EXACT_RANGE_MIN, EXACT_RANGE_MAX);
        // Level 0 ends where distance * pixel_angle * lod_pixels reaches 2 (see voxel_lod_level).
        let ceiling = 2.0 / (pixel_angle.max(1e-6) * exact_range);
        let o = self.range_overrides;
        let absolute = [(o.exact, 2.0), (o.near_lod, 8.0), (o.far_lod, 32.0)].into_iter()
            .find_map(|(radius, cells)| radius.filter(|r| *r > 0.0).map(|r| cells / (pixel_angle.max(1e-6) * r)));
        // An absolute radius from `ranges` replaces the detail setting and the Voxel Distance range.
        let requested = absolute.unwrap_or_else(|| {
            let range_pixels = self.voxel_distance_voxels.map_or(1.0, |range| 2.0 / (pixel_angle.max(1e-6) * range.max(1.0)));
            self.voxel_lod_pixels * range_pixels
        });
        let base = requested.max(ceiling);
        let altitude = camera.distance(self.center) - self.terrain[1];
        let radius = self.radius.max(1.0);
        let t = ((altitude / radius - ORBIT_START_RADII) / (ORBIT_FULL_RADII - ORBIT_START_RADII)).clamp(0.0, 1.0);
        let orbit = t * t * (3.0 - 2.0 * t);
        (base * (1.0 + (ORBIT_COARSEN - 1.0) * orbit)).clamp(MIN_VOXEL_LOD_PIXELS, MAX_VOXEL_LOD_PIXELS)
    }

    /// GPU budget of exact voxel detail, bytes (`None`: a share of the buffer limit). Over budget,
    /// regions fall back to their coarse voxel tier; world data and edits are unaffected.
    pub fn set_voxel_detail_budget(&mut self, bytes: Option<u64>) {
        self.gpu_world.set_detail_budget(bytes);
    }

    /// Requests the X-ray view (see `xray_requested`). Takes effect only while the camera is
    /// inside solid material; backface culling is unchanged because rays leave the start volume.
    pub fn set_xray(&mut self, requested: bool) {
        self.xray_requested = requested;
    }

    /// Whether the voxel holding the camera stops primary rays. Building hulls do not: the camera
    /// may stand inside one. Tracers that show resident voxels only treat procedural terrain as air.
    fn camera_cell_is_solid(&self, world: &VoxelWorld) -> bool {
        let cell = self.focus.floor().as_ivec3();
        let resident_only = self.exact_voxels;
        let material = if resident_only {
            let local = cell & 31;
            world.chunk_index(VoxelWorld::chunk_of(cell))
                .and_then(|index| world.chunk(index).get(local.x, local.y, local.z))
                .unwrap_or(vi_core::AIR)
        } else {
            world.get(cell)
        };
        material != vi_core::AIR && !world.materials().get(material).invisible
    }

    pub(crate) fn compile_rt_pipelines(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        cache: Option<&wgpu::PipelineCache>,
    ) -> crate::rt::RtPipelines {
        let depth = wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };
        crate::rt::RtFrame::compile(device, layout, &Self::hdr_targets(), Some(depth), cache)
    }

    /// Creates or resizes the G-buffer of the RT path and rebinds reallocated acceleration structures.
    fn prepare_rt_frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, internal: (u32, u32), want_gi: bool) {
        let want_gi = want_gi && (!self.defer_unready_effects || self.pipeline_cache.as_ref().is_none_or(|cache| cache.rt_gi_ready()));
        let Some(rt) = self.rt.runtime_mut() else { return };
        if let Some(frame) = rt.frame.as_mut().filter(|f| f.size() != internal) {
            frame.resize(device, &rt.scene, internal);
        }
        if rt.frame.is_none() {
            let started = std::time::Instant::now();
            let pipelines = match &self.pipeline_cache {
                Some(cache) => {
                    let Some(pipelines) = cache.request_rt(device, &self.layout) else { return };
                    pipelines
                }
                None => Self::compile_rt_pipelines(device, &self.layout, None),
            };
            rt.frame = Some(crate::rt::RtFrame::from_pipelines(device, &rt.scene, internal, pipelines));
            log::info!("ray tracing: frame passes for {}x{} ready in {:.2}s", internal.0, internal.1, started.elapsed().as_secs_f32());
        }
        if let Some(frame) = rt.frame.as_mut() {
            frame.indirect_quality = self.indirect_quality;
            frame.sync(device, &rt.scene);
            let had_gi = frame.gi_ready();
            if frame.set_gi(device, queue, &self.layout, want_gi, self.pipeline_cache.as_deref()) && !had_gi {
                if let Some(cache) = &self.pipeline_cache { cache.save_background(); }
            }
        }
    }

    /// Feeds the ray tracing mirror with the world changes of this sync and builds within
    /// `rt_build_budget` candidate BLAS. Starts the runtime on first use.
    fn sync_rt(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &VoxelWorld) {
        self.upload_prep.rt_queue_ms = 0.0;
        if self.startup_base_only { return; }
        if self.render_mode != crate::rt::RenderMode::Rt {
            return;
        }
        if matches!(self.rt, crate::rt::RtSlot::Idle) {
            self.rt = crate::rt::RtSlot::start(device, queue, self.gpu_world.dims(), self.rt_split, self.pipeline_cache.clone());
        }
        let budget = self.rt_build_budget;
        let rescan = self.rt.runtime().is_some() && !self.rt.failed() && !self.gpu_world.rt_candidates_enabled();
        if let Some(rt) = self.rt.runtime_mut() {
            let started = std::time::Instant::now();
            if rescan {
                self.gpu_world.enable_rt_candidates(world);
                rt.scene.replace_candidates(self.gpu_world.take_rt_candidates());
            } else {
                rt.scene.queue_candidates(self.gpu_world.take_rt_candidates());
            }
            self.upload_prep.rt_queue_ms = started.elapsed().as_secs_f32() * 1000.0;
            if rt.poll() {
                rt.build = rt.scene.build(device, queue, budget);
            }
            if self.rt.failed() { self.gpu_world.disable_rt_candidates(); }
        }
    }

    /// Blocks until the ray tracing path has passed its self-test and built all queued regions.
    /// False when it cannot run or `timeout` passes. For benchmarks and tests.
    pub fn wait_for_rt(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, world: &mut VoxelWorld, timeout: std::time::Duration) -> bool {
        if self.render_mode == crate::rt::RenderMode::Dda {
            self.sync(device, queue, world);
            self.wait_for_active_pipelines(device);
            if self.gi || self.progressive != 1 {
                let started = std::time::Instant::now();
                while self.pipeline_cache.as_ref().is_some_and(|cache| cache.request_cached(device, &self.layout).is_none()) {
                    if started.elapsed() >= timeout { return false; }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                return true;
            }
            return self.full_world_pipeline.is_some();
        }
        let started = std::time::Instant::now();
        // One regular sync hands the world to the mirror; after that only the RT part runs, since
        // a full sync would also stream regions in or out while nothing is being drawn.
        self.sync(device, queue, world);
        loop {
            self.sync_rt(device, queue, world);
            if self.rt.settled() && self.pipeline_cache.as_ref()
                .is_none_or(|cache| cache.request_rt(device, &self.layout).is_some())
            {
                return true;
            }
            if self.render_mode == crate::rt::RenderMode::Standard || self.rt.failed() || started.elapsed() >= timeout {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// Ray tracing is the chosen mode but its passes are not drawing yet: the startup self-test or the
    /// first build is still running. False once it works or has given up.
    pub fn rt_pending(&self) -> bool {
        match self.render_mode {
            crate::rt::RenderMode::Standard => false,
            crate::rt::RenderMode::Dda => self.dda_capable && self.dda_resolution_supported && !self.rt_drawn,
            crate::rt::RenderMode::Rt => !self.rt.failed() && !self.rt_drawn,
        }
    }

    /// The last frame actually drew RT and its real GI state was available.
    pub fn rt_gi_active(&self) -> bool {
        self.rt_drawn && self.rt.runtime().and_then(|rt| rt.frame.as_ref()).is_some_and(|frame| frame.gi_ready())
    }

    /// State of the ray tracing path for the debug screen and benchmark reports.
    pub fn rt_build_stats(&self) -> crate::rt::RtBuildStats {
        self.rt.runtime().map_or_else(Default::default, |rt| rt.build)
    }

    pub fn rt_status(&self) -> crate::rt::RtStatus {
        if self.render_mode == crate::rt::RenderMode::Dda {
            let mut status = self.rt.status(true, self.rt_drawn);
            status.state = if self.rt_drawn { "software G-buffer ready" } else if !self.dda_capable || !self.dda_resolution_supported { "unavailable: storage buffer limits" } else { "software G-buffer pending" }.into();
            if let Some(frame) = &self.dda_frame { status.gbuffer_bytes = frame.bytes(); }
            return status;
        }
        self.rt.status(self.render_mode == crate::rt::RenderMode::Rt, self.rt_drawn)
    }

    /// Uploads the in-flight voxels and hides their destination cells in the GPU copy of the
    /// grid. Runs before the voxel upload so the grid and the particles describe one tick.
    fn sync_flights(&mut self, _queue: &wgpu::Queue, world: &VoxelWorld) {
        if world.flights_version() == self.flight_version {
            return;
        }
        self.flight_version = world.flights_version();
        let flights = &world.flights()[..world.flights().len().min(MAX_PARTICLES)];
        // Hidden-grid and dust consumers retain the original flight order and
        // cap; only the draw candidates cache their static size order.
        self.gpu_world.set_hidden(
            flights.iter().filter(|f| f.hides_destination).map(|f| f.destination()),
        );
        if self.dust {
            emit_dust(&mut self.dust_puffs, flights, world.materials(), -1.0);
        }
        prepare_flight_candidates(&mut self.flight_candidates,flights);
    }

    /// CPU selection precedes the instance upload and vertex processing, every frame.
    fn prepare_particles(&mut self, queue: &wgpu::Queue, camera: &Camera, height: u32, alpha: f32) {
        let view = ParticleView::new(camera, height);
        self.particle_cubes = select_particle_instances(&self.flight_candidates,&view,alpha,
            &mut self.particle_scratch,&mut self.particle_ball_draws);
        if bytemuck::cast_slice::<_,u8>(&self.particle_scratch) != bytemuck::cast_slice::<_,u8>(&self.drawn_flights) {
            if !self.particle_scratch.is_empty() {
                queue.write_buffer(&self.particles,0,bytemuck::cast_slice(&self.particle_scratch));
                note_upload(std::mem::size_of_val(self.particle_scratch.as_slice()));
            }
            // Both buffers retain their allocations between frames. The byte
            // comparison still avoids uploads when the drawn subset agrees.
            std::mem::swap(&mut self.drawn_flights,&mut self.particle_scratch);
        }
        self.particle_count = self.drawn_flights.len() as u32;
    }

    fn draw_particle_instances(&self, pass: &mut wgpu::RenderPass<'_>, phase: u32) -> u32 {
        let mut draws = 0;
        if self.particle_cubes > 0 {
            pass.draw(phase * 18..(phase + 1) * 18, 0..self.particle_cubes);
            draws += 1;
        }
        for (vertices, instances) in &self.particle_ball_draws {
            pass.draw(phase * vertices..(phase + 1) * vertices, instances.clone());
            draws += 1;
        }
        draws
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

    /// Replaces the rock fragments drawn by ray marching their own voxel grids, nearest first.
    /// A body only moves its box; a grid is uploaded once per shape. Bodies that do not fit in the
    /// grid store are left out. Returns how many were accepted.
    pub fn set_debris(&mut self, queue: &wgpu::Queue, bodies: &[crate::DebrisBody]) -> usize {
        if !self.debris_store.fits(bodies) {
            // Shapes that are no longer shown still occupy slots: start over with the visible ones.
            self.debris_store.clear();
        }
        let mut writes = Vec::new();
        let mut boxes = Vec::with_capacity(bodies.len());
        for body in bodies {
            let Some(slot) = self.debris_store.slot_for(&body.shape, &mut writes) else { continue };
            boxes.push(crate::debris_gpu::instance_for(body, slot));
        }
        let base = crate::debris_gpu::DEBRIS_BASE_VEC4 * 16;
        let mut uploaded = 0;
        for (offset, bytes) in &writes {
            queue.write_buffer(&self.materials, base + offset, bytes);
            uploaded += bytes.len();
        }
        if uploaded > 0 { note_upload(uploaded); }
        if bytemuck::cast_slice::<_, u8>(&self.debris_boxes) != bytemuck::cast_slice::<_, u8>(&boxes) {
            self.debris_boxes = boxes;
            self.objects_dirty = true;
        }
        self.debris_boxes.len()
    }

    /// When both isolated receipts have been verified, adopt the selected cache
    /// without recreating terrain buffers, history, model instances or layouts.
    pub fn use_verified_selected_cache(&mut self, cache: std::sync::Arc<crate::ShaderCache>) {
        self.pipeline_cache = Some(cache);
        self.startup_base_only = false;
    }

    /// Avoid changing the process recovery journal while a local base shader job is active.
    pub fn base_shader_jobs_pending(&self) -> bool { self.pending_scene_pipelines.is_some() }

    /// Initial model handles are essential for the capsule/controls. Prepare them on the
    /// handover worker so first visible-frame model upload never waits for compilation.
    pub fn prepare_model_pipelines(&mut self, device: &wgpu::Device) {
        if self.models.is_none() {
            self.models = Some(crate::model_gpu::ModelRenderer::new(device, &self.layout, &self.scene_shadows.layout,
                self.pipeline_cache.as_ref()));
            if let Some(cache) = &self.pipeline_cache { cache.save_background(); }
        }
    }

    /// Uploads glTF instances, reusing meshes/textures when only the animation pose changes.
    pub fn set_models(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, instances: &[crate::ModelInstance]) -> anyhow::Result<()> {
        crate::model_gpu::ModelRenderer::validate_instances(instances)?;
        if self.models.is_none() && !instances.is_empty() {
            self.prepare_model_pipelines(device);
        }
        if let Some(models) = &mut self.models {
            models.set_settings(queue, self.model_pbr);
            models.pending = instances.to_vec();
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
        let mut key = [0.0; 20];
        key[..16].copy_from_slice(&view_proj.to_cols_array());
        key[16..19].copy_from_slice(&position.to_array());
        key[19] = self.object_draw_radius;
        if !self.objects_dirty && self.object_view == Some(key) {
            return;
        }
        let ordinary: Vec<_> = self.objects.iter().copied().filter(|o| o.block >= 0.0).collect();
        let markers: Vec<_> = self.objects.iter().copied().filter(|o| o.block < 0.0).collect();
        let (mut visible, outside) = visible_objects(&ordinary, position, view_proj, self.object_draw_radius);
        self.instance_count = visible.len() as u32;
        let (marker_visible, _) = visible_objects(&markers, position, view_proj, self.object_draw_radius);
        self.marker_count = marker_visible.len() as u32;
        visible.extend(marker_visible);
        let debris_visible = visible_debris(&self.debris_boxes, position, view_proj, self.object_draw_radius);
        self.debris_start = visible.len() as u32;
        self.debris_count = debris_visible.len() as u32;
        visible.extend(debris_visible);
        let needed = std::mem::size_of_val(visible.as_slice()) as u64;
        if needed > self.instances.size() {
            self.instances = create_instance_buffer(device, visible.len().next_power_of_two());
        }
        if !visible.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&visible));
            note_upload(std::mem::size_of_val(visible.as_slice()));
        }
        self.outside_count = outside;
        self.object_view = Some(key);
        self.objects_dirty = false;
    }

    pub fn cache_stats(&self) -> crate::CacheStats { self.cached_renderer.as_ref().map_or(crate::CacheStats::default(),|c|c.stats) }

    /// See [`GpuWorld::set_stream_budget_floor_ms`].
    pub fn set_stream_budget_floor_ms(&mut self, floor: Option<f32>) {
        self.gpu_world.set_stream_budget_floor_ms(floor);
    }

    /// Regions waiting for upload within `radius` voxels of the focus.
    pub fn waiting_within(&self, radius: f32) -> u32 {
        self.gpu_world.waiting_within(radius)
    }

    /// Effective exact range of the stream controller, voxels.
    pub fn stream_range(&self) -> f32 {
        self.gpu_world.stream_range()
    }

    /// See [`GpuWorld::unsettled_near`]: regions around the focus still lacking exact data.
    pub fn unsettled_near(&self, world: &VoxelWorld, radius: i32) -> [u32; 3] {
        self.gpu_world.unsettled_near(world, radius)
    }

    /// See [`GpuWorld::region_unsettled`].
    pub fn region_unsettled(&self, world: &VoxelWorld, index: usize) -> bool {
        self.gpu_world.region_unsettled(world, index)
    }

    pub fn upload_stats(&self) -> UploadStats {
        let mut stats = self.gpu_world.stats;
        stats.gpu_bytes += (self.terrain[2] as u64).pow(2) * 6 * 4
            + self.feedback.size()
            + self.feedback_readback.size()
            + self.flags.size()
            + self.normals.gpu_bytes()
            + self.clipmaps.bytes()
            + self.scene_shadows.bytes() + self.viewmodel_shadows.bytes();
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
        note_upload(std::mem::size_of_val(self.flag_words.as_slice()));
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
        // Structure views use the same world-only diagnostic path as ray cost.
        let ray_cost = self.ray_cost || self.structure_debug != 0;
        self.focus = camera.position;
        self.light.flashlight = scene.flashlight;
        for puff in &mut self.dust_puffs {
            if puff.born < 0.0 { puff.born = scene.time; }
        }
        self.dust_puffs.retain(|puff| self.dust && scene.time >= puff.born && scene.time - puff.born < DUST_LIFETIME);
        if !self.dust_puffs.is_empty() {
            queue.write_buffer(&self.dust_buffer, 0, bytemuck::cast_slice(&self.dust_puffs));
            note_upload(std::mem::size_of_val(self.dust_puffs.as_slice()));
        }
        self.feedback_frame = self.feedback_frame.wrapping_add(1);
        self.poll_mode_pipelines();
        match self.pending_scene_pipelines.as_ref().map(|rx| rx.try_recv()) {
            Some(Ok(pipelines)) => {
                self.full_scene_pipelines = Some(pipelines);
                self.pending_scene_pipelines = None;
                log::info!("scene shadow pipelines ready");
            }
            Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) => {
                self.pending_scene_pipelines = None;
                log::warn!("scene shadow pipeline worker stopped unexpectedly");
            }
            _ => {}
        }
        if !self.startup_base_only { self.prepare_wireframe(device); }
        self.prepare_active_pipelines(device);
        if let Some(timer) = &self.timer {
            self.sample_budget.poll(device, timer.period);
            timer.poll_ring();
        }
        let scale = self.render_scale.clamp(MIN_RENDER_SCALE, 1.0);
        let scaled = |v: u32| ((v as f32 * scale).round() as u32).max(1);
        let internal = (scaled(size.0), scaled(size.1));
        self.prepare_particles(queue, camera, internal.1, scene.tick_alpha);
        self.ensure_targets(device, internal);
        // Inside a solid voxel every ray would first have to leave it: skip the world and draw the
        // rest (sky, objects, particles) instead of spending GPU time on the inside.
        let xray = xray_active(self.xray_requested, self.camera_in_solid);
        let trace_world = world_traced(self.world_visible, self.camera_in_solid, self.xray_requested);
        // X-ray uses the DDA primary rays, which skip the start volume (`seeking_air`); the RT
        // G-buffer path has no such skip, so it is left out while the camera is inside rock.
        let mut rt_active = !xray && self.render_mode == self.synced_rt_mode
            && self.render_mode == crate::rt::RenderMode::Rt
            && !self.wireframe
            && !ray_cost && !self.normals_debug && !self.hvic_debug
            && trace_world
            && crate::rt::RtFrame::supported(device, internal)
            && self.rt.ready();
        if rt_active {
            self.prepare_rt_frame(device, queue, internal, self.gi);
            rt_active = self.rt.runtime().is_some_and(|rt| rt.frame.is_some());
        }
        self.rt_drawn = rt_active;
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
        // The next sync assigns level-1 aggregate pages by the footprint this view can reach;
        // coarser voxel detail reaches each LOD level as if pixels were that much larger.
        let lod_pixels = self.effective_lod_pixels(camera.position, pixel_angle);
        // Atmospheric fog depends only on planet size and user settings, never on the streamed range:
        // pulling it in hides nothing that is not loaded and only degrades the picture.
        let fog_start = self.fog_distance_m.max(0.0) * vi_core::units::VOXELS_PER_METRE;
        let fog_density = self.fog_density.max(0.0) * vi_core::units::WORLD_VOXEL_SIZE_M;
        self.gpu_world.set_pixel_angle(pixel_angle * lod_pixels);
        self.last_lod_scale = pixel_angle * lod_pixels;
        let earth_dir = scene.earth_dir.normalize();
        let earth_axis = if earth_dir.y.abs() > 0.9 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let earth_x = earth_dir.cross(earth_axis).normalize();
        let earth_y = earth_x.cross(earth_dir);
        // Camera-relative so object vertices keep precision far from the world origin.
        let view_matrix = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, forward, up);
        let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(camera.fov_y, aspect, NEAR);
        let view_proj = proj * view_matrix;
        if let Some(models) = &mut self.models {
            models.set_settings(queue,self.model_pbr);
            if let Err(error) = models.prepare_instances(device, queue) {
                log::error!("preparing models: {error:#}");
            }
            if self.reflections && !self.wireframe {
                models.prepare_reflections(device, queue, camera.position, self.object_draw_radius);
            }
        }
        self.prepare_objects(device, queue, camera.position, view_proj);
        let (preview_center, preview_axes) = match scene.preview {
            Some(b) => {
                // Three tint states per kind: 0 allowed, 1 blocked, 2 allowed with a warning.
                let state = if !b.valid { 1.0 } else if b.warning { 2.0 } else { 0.0 };
                let flag = 1.0 + 3.0 * b.kind as u32 as f32 + state;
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
        let gi = self.gi || self.hvic_debug;
        let cached_fallback = cached_fallback_allowed(self.render_mode, self.rt.failed(),
            self.rt.ready() && !crate::rt::RtFrame::supported(device, internal));
        let wants_cache = !self.startup_base_only && cached_fallback && (self.progressive != 1 || gi)
            && !self.wireframe && !ray_cost && !self.normals_debug && trace_world && !rt_active;
        let cached_supported = crate::cached::CachedRenderer::supported(device, internal);
        if wants_cache && cached_supported {
            if self.cached_renderer.as_ref().is_none_or(|c| c.size()!=internal) {
                let pipelines = match &self.pipeline_cache {
                    Some(cache) => cache.request_cached(device, &self.layout),
                    None => Some(crate::cached::CachedRenderer::compile(device, &self.layout, None)),
                };
                self.cached_renderer = pipelines.map(|pipelines| crate::cached::CachedRenderer::new(
                    device, internal, &self.layout, self.pipeline_cache.clone(), pipelines,
                ));
            }
            if let Some(c)=&mut self.cached_renderer {c.poll(device,queue.get_timestamp_period());}
        } else { self.cached_renderer=None; }
        let cache_active = wants_cache && self.cached_renderer.is_some();
        let dda_supported = crate::rt::DdaFrame::supported(device, internal);
        self.dda_resolution_supported = dda_supported;
        self.dda_required_fallback = (wants_cache && !cached_supported)
            || (self.render_mode == crate::rt::RenderMode::Rt && self.rt.ready()
                && !crate::rt::RtFrame::supported(device, internal));
        if self.dda_required_fallback && dda_supported && self.full_world_pipeline.is_none() {
            self.prepare_active_pipelines(device);
        }
        let wants_dda = trace_world && !rt_active && !cache_active && !self.wireframe && !ray_cost
            && (self.wants_full_world() || self.rt.failed() || !wants_cache && self.render_mode != crate::rt::RenderMode::Rt);
        if wants_dda && dda_supported && self.full_world_pipeline.is_some() {
            if self.dda_frame.as_ref().is_none_or(|frame| !frame.matches(internal, self.material_detail)) {
                let pipelines = self.full_world_pipeline.as_ref().unwrap().clone();
                self.dda_frame = Some(crate::rt::DdaFrame::new(device, internal, self.material_detail, pipelines));
            }
        } else { self.dda_frame = None; }
        let dda_active = self.dda_frame.is_some();
        if self.render_mode == crate::rt::RenderMode::Dda { self.rt_drawn = dda_active || cache_active; }
        let progressive = 1;
        let split = progressive == PROGRESSIVE_SAMPLES && self.samples_split_lighting;
        let accumulate = progressive == PROGRESSIVE_SAMPLES && !split;
        if (accumulate || split) && !ray_cost && !self.normals_debug {
            // Overlay boxes and rock fragments both end up in the sampled image.
            let current: Vec<ObjectInstance> = self.objects.iter().chain(&self.debris_boxes).copied().collect();
            if self.sample_object_reference.len() != current.len()
                || self.sample_object_reference.iter().zip(&current).any(|(a, b)| {
                    a.material != b.material || a.block != b.block
                        || !Vec3::from(a.center).abs_diff_eq(Vec3::from(b.center), VIEW_POSITION_EPS)
                        || !Vec3::from(a.half_extents).abs_diff_eq(Vec3::from(b.half_extents), 1e-3)
                        || !Vec4::from(a.rotation).abs_diff_eq(Vec4::from(b.rotation), 1e-4)
                })
            {
                // Compare against the last invalidated pose: small rounding errors remain
                // harmless, while slow real movement eventually invalidates the history.
                self.sample_object_reference = current;
                self.world_revision = self.world_revision.wrapping_add(1);
            }
        }
        let debug_flags = scene.show_flagged_chunks as u32
            | if self.surface_grid { 32 } else { 0 }
            | if self.normals_debug { 64 } else { 0 }
            | if self.svo && !self.hashdag { 1024 } else { 0 }
            | if self.hashdag { 4096 } else { 0 }
            | if self.flat_shading { FLAT_SHADING_FLAG } else { 0 }
            | if self.material_detail { MATERIAL_DETAIL_FLAG } else { 0 }
            | if self.model_texel_splatting { MODEL_TEXEL_FLAG } else { 0 }
            | self.normals.frame_flags()
            | (ray_cost as u32) << 1
            | (self.structure_debug.min(15)) << 24
            | (self.light_debug.min(7)) << 13
            | if self.wireframe { WIREFRAME_FLAG } else { 0 }
            | if accumulate { ACCUMULATE_FLAG } else { 0 };
        if !self.gpu_world.changed_regions.is_empty()
            || !self.gpu_world.edited_chunks.is_empty()
            || self.seen_flight_version != self.flight_version
        {
            self.world_revision = self.world_revision.wrapping_add(1);
        }
        self.seen_flight_version = self.flight_version;
        let dynamic_flags = self.dynamic_light.effective(self.subvoxel_light).shader_flags(scene.flashlight);
        let lighting = scene.sun_dir.normalize().extend(scene.sun_intensity + dynamic_flags as f32 * 100.0);
        let light_frame = if split {
            Some(self.sample_lighting.as_mut().expect("lighting buffers prepared").begin(
                *camera, view_proj, self.world_revision, lighting, self.shadows,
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
            let use_hvic = (self.gi && self.hvic) || self.hvic_debug;
            let boxes=if use_hvic { crate::hvic::edit_boxes(&invalidations,self.gpu_world.dims()) } else { Vec::new() };
            self.cached_renderer.as_mut().unwrap().indirect_quality = self.indirect_quality;
            self.cached_renderer.as_mut().unwrap().prepare(device,queue,*camera,
                self.progressive!=1,self.gi || self.hvic_debug,&rects,self.world_revision,lighting.to_array(),self.timer.is_some(),
                use_hvic,&boxes);
        }

        self.normals.prepare(queue, &changed, &edits, self.gpu_world.dims());
        self.clipmaps.prepare(queue, camera.position, &changed, self.gpu_world.dims());
        // Indirect light of the G-buffer path replaces the cached GI there; its history follows the camera.
        let gi_active = rt_active && self.rt.runtime().and_then(|rt| rt.frame.as_ref()).is_some_and(|f| f.gi_ready());
        if gi_active {
            if let Some(frame) = self.rt.runtime_mut().and_then(|rt| rt.frame.as_mut()) {
                frame.gi_begin(queue, view_proj.to_cols_array_2d(), camera.position.extend(0.0).to_array());
            }
        }
        // TAA covers only the plain world pass: the other paths build their own history.
        let taa_active = self.taa && (!self.defer_unready_effects || self.pipeline_cache.as_ref().is_none_or(|cache| cache.taa.get().is_some())) && !self.wireframe && !ray_cost && !self.normals_debug && trace_world
            && !rt_active && !cache_active && !split && !accumulate && block <= 1;
        let jitter = match (&mut self.taa_state, taa_active) {
            (state, true) => state.get_or_insert_with(|| crate::taa::Taa::new(device, self.pipeline_cache.as_deref())).jitter(scale),
            (Some(state), false) => { state.reset(); glam::Vec2::ZERO }
            (None, false) => glam::Vec2::ZERO,
        };
        // Moving the image by -jitter in NDC makes raster draws sample the same sub-pixel as the primary rays.
        let clip_jitter = if taa_active {
            Mat4::from_translation(Vec3::new(-jitter.x * 2.0 / internal.0 as f32, jitter.y * 2.0 / internal.1 as f32, 0.0))
        } else { Mat4::IDENTITY };
        let view_proj_jittered = clip_jitter * view_proj;
        let bloom_on = self.bloom_strength > 0.0 && (!self.defer_unready_effects || self.pipeline_cache.as_ref().is_none_or(|cache| cache.bloom.get().is_some())) && !self.wireframe && !ray_cost && !self.normals_debug;
        let uniforms = FrameUniforms {
            view_proj: view_proj_jittered.to_cols_array_2d(),
            cam_pos: camera.position.extend(pixel_angle).to_array(),
            cam_right: (right * (tan_half * aspect)).extend(self.space_haze.clamp(0.0, 2.0)).to_array(),
            cam_up: (up * tan_half).extend(self.lunar_tint.clamp(0.0, 1.0)).to_array(),
            cam_fwd: forward.extend(dynamic_flags as f32).to_array(),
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
            highlight: {
                let c = scene.highlight.unwrap_or(IVec3::splat(-1));
                [c.x, c.y, c.z, scene.voxel_highlight.map_or(if scene.highlight.is_some() { 1 } else { 0 }, |m| i32::from(m) + 2)]
            },
            preview_center,
            preview_x: preview_axes[0],
            preview_y: preview_axes[1],
            preview_z: preview_axes[2],
            preview_part: scene.preview.map_or([0.0; 4], |b| b.part_half_extents.extend(0.0).to_array()),
            preview_parts: scene.preview.map_or([[0.0; 4]; 64], |b| b.parts),
            params: [
                NEAR,
                internal.0 as f32 / size.0.max(1) as f32,
                internal.1 as f32 / size.1.max(1) as f32,
                self.shadows.shader_value(),
            ],
            // A complete candidate scene may prove an interval empty. While builds are queued,
            // missing candidates fall back to the current geometry for that interval only.
            lod_distances: [
                gi_active as u8 as f32,
                self.exact_voxels as u8 as f32,
                (rt_active && self.rt.settled()) as u8 as f32,
                2.0 * self.radius,
            ],
            terrain: self.terrain,
            generator: self.generator,
            dims: [
                self.gpu_world.dims(),
                debug_flags,
                self.feedback_frame,
                self.gpu_world.root_height(),
            ],
            anim: [scene.tick_alpha.clamp(0.0, 1.0), block as f32,
                light_frame.as_ref().map_or(if accumulate { phase % SAMPLE_WRAP } else { phase }, |f| f.sample_index) as f32, stamp as f32],
            samples: [if split { 0 } else { self.sample_cursor }, sample_count, tiles_x, tiles],
            clip_levels: self.clipmaps.levels,
            previous_view_proj: light_frame.as_ref().map_or([[0.0; 4]; 4], |f| f.previous_view_proj),
            previous_cam_pos: light_frame.as_ref().map_or([0.0; 4], |f| f.previous_camera),
            history_state: light_frame.as_ref().map_or([0; 4], |f| f.state),
            fog: [
                fog_start,
                fog_density,
                self.terrain[1] + (self.radius * 0.03).clamp(24.0, 128.0),
                (self.radius * 0.03).clamp(24.0, 128.0),
            ],
            // w: voxel detail, see `lod_pixels` in common.wgsl.
            fog_color: [self.fog_color[0], self.fog_color[1], self.fog_color[2], lod_pixels],
            helmet: [scene.helmet_visible as u8 as f32, self.gpu_world.explicit_radius(), if self.reflections { self.reflection_quality as u8 as f32 + 1.0 } else { 0.0 }, self.terrain_lipschitz],
            light_origin: self.light.window_uniform(&self.light.field),
            // The ambient layer (x, w) needs no light data, so it stays on while the field loads.
            light_params: {
                let slider = (self.cave_ambient / CAVE_AMBIENT_UNIT).clamp(0.0, 3.0);
                let ambient = crate::cave_ambient::strength(slider);
                let radius = crate::cave_ambient::radius_m(slider) * crate::cave_ambient::VOXELS_PER_METRE;
                if self.light.synced {
                    [ambient, 1.0, if self.light.field.has_glow() { 1.0 } else { 0.0 }, radius]
                } else {
                    [ambient, 0.0, 0.0, radius]
                }
            },
            taa: [jitter.x, jitter.y, taa_active as u8 as f32, 0.0],
            post: [
                if scene.exposure.is_finite() && scene.exposure > 0.0 { scene.exposure } else { 1.0 },
                if bloom_on { self.bloom_strength.clamp(0.0, 4.0) } else { 0.0 },
                self.vignette.clamp(0.0, 1.0),
                self.saturation.clamp(0.0, 2.0),
            ],
            grade: [self.contrast.clamp(0.5, 2.0), SPLIT_TONE_STRENGTH,
                self.light_shafts as u8 as f32, self.dust_motes as u8 as f32],
            light_far: self.light.window_uniform(&self.light.far),
            cave_fog: if trace_world && !xray && fog_density > 0.0 {
                self.cave_stream_fog.uniform(std::time::Instant::now())
            } else {
                CaveFogUniform::zeroed()
            },
        };
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&uniforms));
        note_upload(std::mem::size_of_val(&uniforms));
        // Same physical camera and near-depth convention for environment
        // lighting and composite, but a separate fixed foreground perspective.
        // Normal player models still bind the world uniforms.
        if self.models.as_ref().is_some_and(|m| m.has_viewmodels()) {
            let viewmodel_tan = (VIEWMODEL_FOV_Y*0.5).tan();
            let mut first_person = uniforms;
            first_person.view_proj = (clip_jitter * foreground_projection(aspect) * view_matrix).to_cols_array_2d();
            first_person.cam_right = (right*(viewmodel_tan*aspect)).extend(uniforms.cam_right[3]).to_array();
            first_person.cam_up = (up*viewmodel_tan).extend(uniforms.cam_up[3]).to_array();
            first_person.cam_pos[3] = 2.0*viewmodel_tan/internal.1 as f32;
            queue.write_buffer(&self.viewmodel_uniforms, 0, bytemuck::bytes_of(&first_person));
            note_upload(std::mem::size_of_val(&first_person));
        }
        // Control timers feed the Cached Progressive budget and run whenever it is active;
        // diagnostic timers (and the extra passes that isolate categories) only while profiling.
        let span = self.timer.as_ref().filter(|_| self.profiling || self.track_frame_time);
        // A single timestamp pair avoids splitting draw passes for adaptive resolution.
        let diag = span.filter(|timer| self.profiling || !timer.frame_span);
        let control = if cache_active { self.timer.as_ref() } else { diag };
        if let Some(timer) = span {
            timer.frame_writes(encoder, false);
        }
        let shadow_enabled = self.model_shadows && self.shadows != ShadowMode::Off && !self.wireframe && !ray_cost && (!self.normals_debug || self.light_debug == 3);
        // The depth map's reach follows its resolution, so a texel stays finer than a voxel at any draw radius.
        let shadow_reach = self.scene_shadows.reach(self.shadow_draw_radius());
        let shadow_dirty = self.scene_shadows.prepare(queue, camera.position, scene.sun_dir, shadow_reach,
            shadow_enabled, self.models.as_ref().map_or(0, |m| m.shadow_revision()));
        let mut draws = if shadow_dirty {
            self.scene_shadows.encode(encoder, self.models.as_ref(), camera.position, shadow_reach,
                diag.and_then(|timer| timer.writes(SLOT_MODEL_SHADOWS as u32)), false)
        } else { 0 };
        let has_viewmodels = self.models.as_ref().is_some_and(|m| m.has_viewmodels());
        // The player-free map also lights the visible player body, so it never shadows itself.
        let has_player = self.models.as_ref().is_some_and(|m| m.has_visible_player());
        if self.viewmodel_shadows.prepare(queue, camera.position, scene.sun_dir, shadow_reach,
            shadow_enabled && (has_viewmodels || has_player), self.models.as_ref().map_or(0, |m| m.shadow_revision())) {
            draws += self.viewmodel_shadows.encode(encoder, self.models.as_ref(), camera.position,
                shadow_reach, diag.and_then(|timer| timer.writes(SLOT_VIEWMODEL_SHADOWS as u32)), true);
        }
        let mut model_stats = crate::model_gpu::ModelDrawStats::default();
        self.normals.encode(encoder, &self.source_group, diag.map(|timer| timer.compute_writes(SLOT_NORMALS as u32)));
        self.clipmaps.encode(
            encoder,
            &self.source_group,
            control.map(|timer| timer.compute_writes(SLOT_CLIPMAPS as u32)),
        );
        if self.vortices.is_none() && !self.vortex_inputs.is_empty()
            && (!self.defer_unready_effects || self.pipeline_cache.as_ref().is_none_or(|cache| cache.vortex.get().is_some())) {
            self.vortices = Some(crate::vortex::VortexRenderer::new(device, self.pipeline_cache.as_deref()));
            if let Some(cache) = &self.pipeline_cache { cache.save_background(); }
        }
        if let Some(vortices) = &mut self.vortices {
            vortices.prepare(device, queue, &self.vortex_inputs, self.vortex_settings, camera,
                view_proj_jittered, scene.time, NEAR, internal, &self.targets.as_ref().unwrap().depth);
        }
        if self.debris_count == 0 || self.wireframe || ray_cost || split {
            self.debris_targets = None;
        } else if self.debris_targets.as_ref().is_none_or(|t| t.size != internal) {
            self.debris_targets = Some(DebrisTargets::new(device, internal, &self.debris_resolve.layout));
        }
        let targets = self.targets.as_ref().expect("targets created above");

        let timer = control;
        if self.wireframe {
            let pipelines = self.wire_pipelines.as_ref().expect("wireframe prepared");
            let mut pass = scene_pass(encoder, targets, None, "triangle wireframe", true, 0);
            pass.set_bind_group(0, &self.bind_group, &[]);
            if self.world_visible {
                pass.set_pipeline(&pipelines.scene.particles);
                self.draw_particle_instances(&mut pass, 0);
                pass.set_pipeline(&pipelines.scene.objects);
                pass.set_vertex_buffer(0, self.instances.slice(..));
                pass.draw(0..18, 0..self.outside_count);
                if self.outside_count < self.instance_count {
                    pass.set_pipeline(&pipelines.scene.inside);
                    pass.draw(0..36, self.outside_count..self.instance_count);
                }
                self.draw_debris(&mut pass, &pipelines.scene.debris, None);
            }
            if let Some(models) = &self.models {
                models.draw(&mut pass, camera.position, self.object_draw_radius, true, DrawSet::Scene);
            }
        } else {
        if cache_active {
            self.cached_renderer.as_ref().unwrap().encode_prepare(encoder,&self.bind_group,
                timer.map(|t|t.compute_writes(SLOT_CACHE as u32)));
            if self.screen_smoothing {
                // Hits first, so the shading pass can read every neighbour's normal.
                let mut hits = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    multiview_mask: None,
                    label: Some("cached voxel hits"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                        view: &targets.hdr, resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: timer.and_then(|t| t.writes(SLOT_CACHE_HITS as u32)),
                    occlusion_query_set: None,
                });
                self.cached_renderer.as_ref().unwrap().draw_hits(&mut hits, &self.bind_group);
            }
            let mut pass=scene_pass(encoder,targets,timer,"cached voxel geometry",true,SLOT_WORLD as u32);
            self.cached_renderer.as_ref().unwrap().draw(&mut pass,&self.bind_group,self.screen_smoothing);
            draws += 1;
        } else if trace_world && split {
            self.encode_split_lighting(encoder, targets, timer);
        } else if trace_world && accumulate {
            if seed_samples {
                {
                    // Every pixel gets its own current primary hit, including while the
                    // camera moves. The budgeted lighting passes refine this full image.
                    let mut pass = scene_pass(encoder, targets, timer, "full-resolution sample seed", true, 9);
                    pass.set_bind_group(0, &self.bind_group, &[]);
                    pass.set_pipeline(&self.sky_pipeline);
                    pass.draw(0..3, 0..1);
                    pass.set_pipeline(&self.world_pipeline);
                    pass.draw(0..3, 0..1);
                    if !ray_cost {
                        if self.opaque_particles() > 0 {
                            pass.set_pipeline(&self.particle_pipeline);
                            self.draw_particle_instances(&mut pass, 0);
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
                if !ray_cost {
                    draws += self.encode_debris(encoder, targets, &self.debris_pipeline);
                }
                let color = |view| Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                    view, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    multiview_mask: None,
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
                Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })
            };
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    multiview_mask: None,
                    label: Some("world (budgeted sample trace)"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment { depth_slice: None, view: &targets.sample_color, resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } }),
                        Some(wgpu::RenderPassColorAttachment { depth_slice: None, view: &targets.sample_aux, resolve_target: None,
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
                let sample_attachment = |view| Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                    view, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                });
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    multiview_mask: None,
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
                if !ray_cost {
                    for batch_phase in 0..sample_count / tiles {
                        pass.set_viewport((batch_phase % 8 * tiles_x) as f32, (batch_phase / 8 * tiles_y) as f32,
                            tiles_x as f32, tiles_y as f32, 0.0, 1.0);
                        if self.opaque_particles() > 0 {
                            pass.set_pipeline(&pipelines.particles);
                            self.draw_particle_instances(&mut pass, batch_phase);
                        }
                        if self.instance_count > 0 {
                            pass.set_pipeline(&pipelines.objects);
                            pass.draw(batch_phase * 18..(batch_phase + 1) * 18, 0..self.outside_count);
                            if self.outside_count < self.instance_count {
                                pass.set_pipeline(&pipelines.inside);
                                pass.draw(batch_phase * 36..(batch_phase + 1) * 36, self.outside_count..self.instance_count);
                            }
                        }
                        self.draw_debris(&mut pass, &pipelines.debris, Some(batch_phase));
                    }
                }
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    multiview_mask: None,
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
        } else if trace_world && block > 1 {
            let history = |view, load| {
                Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })
            };
            let clear = wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT);
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    multiview_mask: None,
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
                    multiview_mask: None,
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
            let rt_frame = if rt_active { self.rt.runtime().and_then(|rt| rt.frame.as_ref()) } else { None };
            if let Some(frame) = rt_frame {
                frame.encode(
                    encoder,
                    self.render_mode == crate::rt::RenderMode::Dda,
                    self.shadows != ShadowMode::Off,
                    &self.bind_group,
                    diag.map(|t| t.compute_writes(SLOT_RT_TRACE as u32)),
                    // NOTE: `compute_writes` marks the slot as written and resolved. A pass that is
                    // skipped (shadows off, GI off) must not ask for its timestamps, or the slot
                    // resolves old ticks and F3 shows a time for work that did not run.
                    diag.filter(|_| self.shadows != ShadowMode::Off).map(|t| t.compute_writes(SLOT_RT_SHADOW as u32)),
                    diag.filter(|_| frame.gi_ready()).map(|t| t.compute_writes(SLOT_GI as u32)),
                );
            }
            #[cfg(test)]
            let reference = self.reference_world_pipeline.as_ref();
            #[cfg(not(test))]
            let reference: Option<&wgpu::RenderPipeline> = None;
            if let Some(frame) = self.dda_frame.as_ref().filter(|_| reference.is_none()) {
                frame.encode(encoder, self.shadows != ShadowMode::Off, &self.bind_group,
                    diag.map(|t| t.compute_writes(SLOT_RT_TRACE as u32)),
                    diag.filter(|_| self.shadows != ShadowMode::Off).map(|t| t.compute_writes(SLOT_RT_SHADOW as u32)));
            }
            let mut pass = scene_pass(encoder, targets, timer, "world", true, SLOT_WORLD as u32);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);
            draws += 1;
            if let Some(frame) = rt_frame {
                frame.draw_light(&mut pass);
                draws += 1;
            } else if let Some(reference) = reference.filter(|_| trace_world) {
                pass.set_pipeline(reference);
                pass.draw(0..3, 0..1);
                draws += 1;
            } else if let Some(frame) = &self.dda_frame {
                frame.draw_light(&mut pass);
                draws += 1;
            } else if trace_world {
                pass.set_pipeline(&self.world_pipeline);
                pass.draw(0..3, 0..1);
                draws += 1;
            }
        }
        if cache_active && (self.gi || self.hvic_debug) {
            let cached = self.cached_renderer.as_ref().unwrap();
            let hvic = cached.hvic_active();
            cached.draw_gi(encoder,&targets.hdr,&self.bind_group,
                if hvic { None } else { timer.and_then(|t|t.writes(SLOT_GI as u32)) },
                if hvic { timer.map(|t|t.split_writes(SLOT_GI as u32)) } else { None },
                self.hvic_debug);
            draws += 1;
        }
        // The ray cost view shows primary rays only; rasterized boxes would cover them.
        if (self.world_visible || self.instance_count > 0) && !ray_cost && !accumulate && !split {
            let particles = self.opaque_particles() > 0;
            let boxes = self.instance_count > 0;
            if diag.is_some() {
                // Profiling isolates the two categories into their own passes. Without it they
                // share one pass, so the profiler is the only thing changing the pass structure.
                if particles {
                    let mut pass = scene_pass(encoder, targets, diag, "voxel particles", false, SLOT_PARTICLES as u32);
                    draws += self.draw_particles(&mut pass);
                }
                if boxes {
                    let mut pass = scene_pass(encoder, targets, diag, "legacy boxes", false, SLOT_BOXES as u32);
                    draws += self.draw_boxes(&mut pass);
                }
            } else if particles || boxes {
                let mut pass = scene_pass(encoder, targets, None, "objects", false, SLOT_BOXES as u32);
                if particles {
                    draws += self.draw_particles(&mut pass);
                }
                if boxes {
                    draws += self.draw_boxes(&mut pass);
                }
            }
            let debris = self.full_scene_pipelines.as_ref().map_or(&self.debris_pipeline, |p| &p.debris);
            draws += self.encode_debris(encoder, targets, debris);
        }
        if !ray_cost {
            if let Some(models) = &self.models {
                let mut pass = scene_pass(encoder, targets, diag, "glTF PBR models", false, SLOT_MODELS as u32);
                pass.set_bind_group(0, &self.bind_group, &[]);
                let mut drawn = models.draw(&mut pass, camera.position, self.object_draw_radius, false, DrawSet::World);
                if has_player {
                    pass.set_bind_group(0, &self.player_group, &[]);
                    let p = models.draw(&mut pass, camera.position, self.object_draw_radius, false, DrawSet::Player);
                    drawn.drawn += p.drawn; drawn.culled += p.culled; drawn.draw_calls += p.draw_calls;
                }
                draws += drawn.draw_calls;
                model_stats.drawn += drawn.drawn;
                model_stats.culled += drawn.culled;
                model_stats.draw_calls += drawn.draw_calls;
            }
        }
        if self.world_visible && !ray_cost && !self.normals_debug && self.dust && !self.dust_puffs.is_empty() {
            if let Some(pipeline) = &self.smoke_pipeline {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    multiview_mask: None,
                    label: Some("smoke"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                        view: &targets.hdr,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: diag.and_then(|t| t.writes(SLOT_SMOKE as u32)),
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_bind_group(1, &targets.smoke_group, &[]);
                pass.draw(0..36, 0..self.dust_puffs.len() as u32);
                draws += 1;
            }
        }
        }
        if !ray_cost && !self.wireframe && !self.vortex_inputs.is_empty() {
            if let Some(vortices) = &self.vortices {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    multiview_mask: None,
                    label: Some("vacuum vortex"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                        view: &targets.hdr, resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    // A read-only depth attachment may also be sampled for soft intersections.
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth, depth_ops: None, stencil_ops: None,
                    }),
                    timestamp_writes: diag.and_then(|t| t.writes(SLOT_VORTEX as u32)), occlusion_query_set: None,
                });
                vortices.draw(&mut pass);
                draws += 1;
            }
        }
        // Draw the marker after all 3D geometry. Reversed depth selects a muted tint
        // where another surface is closer, without modifying the scene depth.
        if self.world_visible && !ray_cost && !self.normals_debug && self.marker_count > 0 {
            let mut pass = scene_pass(encoder, targets, None, "dig marker overlay", false, 1);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_vertex_buffer(0, self.instances.slice(..));
            let range = self.instance_count..self.instance_count + self.marker_count;
            pass.set_pipeline(&self.marker_occluded_pipeline);
            pass.draw(0..36, range.clone());
            pass.set_pipeline(&self.marker_visible_pipeline);
            pass.draw(0..36, range);
            draws += 2;
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("first-person tools"), multiview_mask: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.hdr, depth_slice: None, resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.viewmodel_depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }), timestamp_writes: diag.and_then(|t| t.writes(SLOT_VIEWMODELS as u32)), occlusion_query_set: None,
            });
            if has_viewmodels && !ray_cost {
                pass.set_bind_group(0, &self.viewmodel_group, &[]);
                let stats = self.models.as_ref().unwrap().draw(&mut pass, camera.position,
                    self.object_draw_radius, self.wireframe, DrawSet::Viewmodel);
                draws += stats.draw_calls;
                model_stats.draw_calls += stats.draw_calls;
                model_stats.drawn += stats.drawn;
                model_stats.culled += stats.culled;
            }
        }
        let taa_camera = crate::taa::TaaCamera {
            view_proj, position: camera.position, forward, right: right * (tan_half * aspect), up: up * tan_half, near: NEAR,
        };
        let taa_group = if taa_active {
            let taa = self.taa_state.as_mut().expect("created with the jitter");
            taa.encode(device, queue, encoder, &taa_camera, jitter, internal, size, &targets.hdr, &targets.depth,
                &targets.viewmodel_depth, diag.and_then(|t| t.writes(SLOT_TAA as u32)));
            Some(taa.composite_group(device, &self.composite_layout, &targets.depth, &targets.viewmodel_depth,
                targets.bloom.result(), targets.bloom.sampler()))
        } else { None };
        // Glow of the final scene image: the resolved TAA frame when TAA runs, the raw HDR otherwise.
        if bloom_on {
            let source = match (&self.taa_state, taa_active) {
                (Some(taa), true) => taa.output(),
                _ => &targets.hdr,
            };
            let pipelines = self.bloom_pipelines.get_or_insert_with(|| crate::bloom::BloomPipelines::get(device, self.pipeline_cache.as_deref()));
            targets.bloom.encode(device, encoder, pipelines, source);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                multiview_mask: None,
                label: Some("composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None,
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: diag.and_then(|t| t.writes(SLOT_COMPOSITE as u32)),
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_bind_group(1, taa_group.as_ref().unwrap_or(&targets.composite_group), &[]);
            pass.draw(0..3, 0..1);
            draws += 1;
        }
        if taa_active {
            if let Some(taa) = &mut self.taa_state { taa.finish(&taa_camera); }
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
        self.frame_stats = RenderFrameStats {
            draw_calls: draws,
            models_drawn: model_stats.drawn,
            models_culled: model_stats.culled,
            model_draw_calls: model_stats.draw_calls,
            flying_voxels: self.particle_count,
            smoke_puffs: if self.dust { self.dust_puffs.len() as u32 } else { 0 },
            legacy_boxes: self.instance_count,
            upload_bytes: UPLOAD_BYTES.swap(0, std::sync::atomic::Ordering::Relaxed),
        };
        self.normals.finish(encoder);
        if self.profiling {
            let timings = self.gpu_timings();
            self.normals.log_stats(timings.latest.map(|times| (timings.measured, times.normals)));
        }
        if let Some(t) = span {
            t.frame_writes(encoder, true);
        }
        if let Some(t) = timer.or(span) {
            t.resolve_written(encoder, span.is_some() && !self.blocking_timer_readback, span.is_some() && self.blocking_timer_readback);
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

    /// Flying voxel cubes of the object pass. Returns the draw calls recorded.
    fn draw_particles(&self, pass: &mut wgpu::RenderPass<'_>) -> u32 {
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_pipeline(self.full_scene_pipelines.as_ref().map_or(&self.particle_pipeline, |p| &p.particles));
        // Three camera-facing faces per cube (see vs_particle).
        self.draw_particle_instances(pass, 0)
    }

    /// Legacy box objects of the object pass. Returns the draw calls recorded.
    fn draw_boxes(&self, pass: &mut wgpu::RenderPass<'_>) -> u32 {
        pass.set_bind_group(0, &self.bind_group, &[]);
        let mut draws = 0;
        if self.instance_count > 0 {
            pass.set_pipeline(self.full_scene_pipelines.as_ref().map_or(&self.object_pipeline, |p| &p.objects));
            pass.set_vertex_buffer(0, self.instances.slice(..));
            pass.draw(0..18, 0..self.outside_count);
            draws += 1;
            if self.outside_count < self.instance_count {
                pass.set_pipeline(self.full_scene_pipelines.as_ref().map_or(&self.object_inside_pipeline, |p| &p.inside));
                pass.draw(0..36, self.outside_count..self.instance_count);
                draws += 1;
            }
        }
        draws
    }

    fn encode_debris(&self, encoder: &mut wgpu::CommandEncoder, targets: &Targets, visibility: &wgpu::RenderPipeline) -> u32 {
        let Some(surface) = self.debris_targets.as_ref() else { return 0 };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("debris visibility"), multiview_mask: None,
                color_attachments: &surface.views.each_ref().map(|view| Some(wgpu::RenderPassColorAttachment {
                    view, resolve_target: None, depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })),
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None, occlusion_query_set: None,
            });
            pass.set_bind_group(0, &self.bind_group, &[]);
            self.draw_debris(&mut pass, visibility, None);
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("debris lighting"), multiview_mask: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.hdr, resolve_target: None, depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None,
        });
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_bind_group(1, &surface.group, &[]);
        self.draw_debris(&mut pass, &self.debris_resolve.pipeline, None);
        2
    }

    /// Rock fragments: one box each, the fragment shader marches the body's own voxel grid.
    /// `batch` selects the sample tile of the budgeted Samples pass. Returns the draw calls recorded.
    fn draw_debris(&self, pass: &mut wgpu::RenderPass<'_>, pipeline: &wgpu::RenderPipeline, batch: Option<u32>) -> u32 {
        if self.debris_count == 0 { return 0; }
        pass.set_pipeline(pipeline);
        pass.set_vertex_buffer(0, self.instances.slice(..));
        let vertices = batch.map_or(0..36, |b| b * 36..(b + 1) * 36);
        pass.draw(vertices, self.debris_start..self.debris_start + self.debris_count);
        1
    }

    /// Both loose voxel cubes and coherent portions remain opaque when dust is enabled.
    fn opaque_particles(&self) -> u32 {
        self.particle_count
    }

    /// Split-lighting Samples: surface buffers at full resolution with sun visibility traced
    /// separately, so the lighting history never holds geometry. Timers: 0 surfaces, 6 sun
    /// rays, 9 lighting history, 7 composition (reported together as the world pass).
    fn encode_split_lighting(&self, encoder: &mut wgpu::CommandEncoder, targets: &Targets, timer: Option<&GpuTimer>) {
        let lighting = self.sample_lighting.as_ref().expect("lighting buffers created with the targets");
        let i = lighting.index;
        let surfaces = &lighting.geometry[i];
        let cleared = |view| Some(wgpu::RenderPassColorAttachment { depth_slice: None,
            view, resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                multiview_mask: None,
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
            pass.set_pipeline(self.cached_traces.geometry.as_ref().expect("surface pipeline prepared"));
            pass.draw(0..3, 0..1);
            let scene = self.geometry_scene.as_ref().expect("surface scene pipelines prepared");
            if !self.ray_cost {
                if self.opaque_particles() > 0 {
                    pass.set_pipeline(&scene.particles);
                    self.draw_particle_instances(&mut pass, 0);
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
                self.draw_debris(&mut pass, &scene.debris, None);
            }
        }
        let fullscreen = |encoder: &mut wgpu::CommandEncoder, label, view, index, pipeline: &Option<wgpu::RenderPipeline>, groups: &[&wgpu::BindGroup]| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                multiview_mask: None,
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
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        rx.recv().ok()?.ok()?;
        let ticks: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
        t.readback.unmap();
        Some(PassTimes::from_ticks(&ticks, t.period))
    }

    /// Switches diagnostic GPU timing on or off. Turning it on drops stale results; turning it
    /// off stops the extra passes and readback copies at once (in-flight ones drain on their own).
    pub fn set_profiling(&mut self, on: bool) {
        if on && !self.profiling {
            if let Some(timer) = &self.timer {
                timer.reset_results();
            }
        }
        self.profiling = on;
    }

    pub fn profiling(&self) -> bool {
        self.profiling
    }

    /// Newest non-blocking GPU timings. `supported` is false without timestamp queries.
    pub fn gpu_timings(&self) -> GpuTimings {
        self.timer.as_ref().map_or_else(GpuTimings::default, GpuTimer::timings)
    }

    /// Counters of the last rendered frame.
    pub fn frame_stats(&self) -> RenderFrameStats {
        self.frame_stats
    }

    /// Last sparse batch and its asynchronously measured GPU cost.
    pub fn samples_stats(&self) -> SamplesStats {
        self.sample_budget.stats
    }

    pub fn preparing(&self) -> bool {
        self.startup_base_only || self.defer_unready_effects || self.pending_scene_pipelines.is_some() || (self.dust && self.smoke_pipeline.is_none())
            || self.pending_mode_pipelines.is_some()
            || self.pipeline_cache.as_ref().is_some_and(|cache| cache.cached_pending())
            || self.cached_renderer.as_ref().is_some_and(|c|c.preparing())
            || (self.wants_full_world() && self.full_world_pipeline.is_none())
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
        multiview_mask: None,
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment { depth_slice: None,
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
    world: &VoxelWorld,
) -> (wgpu::TextureView, [f32; 4]) {
    let (res, data) = world.generator().height_data();
    let levels = max_mips(res, data);
    let materials = world.generator().surface_material_map();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("procedural moon terrain and cave field"),
        // Layers 0..6: height; 6..12: surface material; 12..30: linear RGB; 30..36: cave distance.
        size: wgpu::Extent3d {
            width: res,
            height: res,
            depth_or_array_layers: 36,
        },
        mip_level_count: levels.len() as u32 + 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    write_height_level(queue, &texture, 0, 0, res, data);
    write_height_level(queue, &texture, 0, 6, res, materials.data().1);
    let (cave_res, cave_data) = world.generator().surface_cave_data();
    write_height_level(
        queue,
        &texture,
        vi_world::generator::SURFACE_CAVE_MAP_MIP,
        30,
        cave_res,
        cave_data,
    );
    for (m, (size, level)) in levels.iter().enumerate() {
        write_height_level(queue, &texture, m as u32 + 1, 0, *size, level);
    }
    // Filter actual linear colors, never material IDs. Each channel occupies six cube faces.
    for channel in 0..3 {
        let mut colors: Vec<f32> = materials.data().1.iter().map(|&m| world.materials().get(m as u8).color[channel]).collect();
        let mut size = res;
        let mut mip = 0;
        loop {
            write_height_level(queue, &texture, mip, 12 + channel as u32*6, size, &colors);
            if size == 1 { break; }
            let n = (size/2).max(1);
            let mut next = Vec::with_capacity((6*n*n) as usize);
            for face in 0..6 { for y in 0..n { for x in 0..n {
                let mut sum = 0.0;
                for dy in 0..2 { for dx in 0..2 {
                    sum += colors[(face*size*size+(2*y+dy).min(size-1)*size+(2*x+dx).min(size-1)) as usize];
                } }
                next.push(sum*0.25);
            } } }
            colors = next; size = n; mip += 1;
        }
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
fn write_height_level(queue: &wgpu::Queue, texture: &wgpu::Texture, mip_level: u32, first_layer: u32, size: u32, texels: &[f32]) {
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
                origin: wgpu::Origin3d { x: 0, y: 0, z: first_layer + if faces_at_once { 0 } else { write as u32 } },
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&texels[range]),
            layout,
            wgpu::Extent3d { width: size, height: size, depth_or_array_layers: depth },
        );
    }
}

/// Maximum pyramid of the six `res`Р В Р’В Р вЂ™Р’В Р В Р вЂ Р В РІР‚С™Р Р†РІР‚С›РЎС›Р В Р’В Р вЂ™Р’В Р В Р вЂ Р В РІР‚С™Р вЂ™Р’В  height-map faces, mip 1 upwards: (edge, texels). Each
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
    } else if matches!(material.name.as_str(), "glow" | "spark" | "tool_marker" | "rail_error" | "light_cube_white" | "light_cube_green" | "light_cube_green_dim") {
        1.0
    } else if material.name.starts_with("asteroid_rock") {
        // Objects shader tiles a 4x4-texel rock texture per voxel over it; the albedo stays the base colour.
        -2.0
    } else if matches!(
        material.state,
        MaterialState::Solid | MaterialState::Granular
    ) {
        // The fraction selects the shared surface pattern, see `material_look` in material_detail.wgsl.
        -1.0 - material.look.gpu_id() as f32 / 16.0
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
    // Behind the 256 material entries: the brick light window, one f32 per brick (see common.wgsl).
    debug_assert_eq!(data.len() as u64, LIGHT_BASE_VEC4);
    let light_bytes = ((LIGHT_WINDOW as u64).pow(3) + (FAR_LIGHT_WINDOW as u64).pow(3)) * 4;
    // Behind the light fields: the ray-marched rock fragments' voxel grids (debris_gpu.rs).
    debug_assert_eq!(LIGHT_BASE_VEC4 * 16 + light_bytes, crate::debris_gpu::DEBRIS_BASE_VEC4 * 16);
    let light_bytes = light_bytes + crate::debris_gpu::DEBRIS_REGION_BYTES;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("materials"),
        size: (data.len() * 16) as u64 + light_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    let mut bytes = vec![0u8; data.len() * 16 + light_bytes as usize];
    let material_end = data.len() * 16;
    bytes[..material_end].copy_from_slice(bytemuck::cast_slice(&data));
    let light_end = crate::debris_gpu::DEBRIS_BASE_VEC4 as usize * 16;
    let unknown = (vi_world::light::UNKNOWN_SAMPLE as f32).to_ne_bytes();
    for sample in bytes[material_end..light_end].chunks_exact_mut(4) {
        sample.copy_from_slice(&unknown);
    }
    buffer.slice(..).get_mapped_range_mut().unwrap().copy_from_slice(&bytes);
    buffer.unmap();
    buffer
}

fn merge_emitters(mut emitters: Vec<(IVec3, u8)>) -> Vec<(IVec3, u8)> {
    emitters.sort_unstable_by_key(|(point, _)| (point.x, point.y, point.z));
    let mut merged: Vec<(IVec3, u8)> = Vec::with_capacity(emitters.len());
    for (point, level) in emitters {
        if let Some(last) = merged.last_mut() {
            if last.0 == point { last.1 = last.1.max(level); continue; }
        }
        merged.push((point, level));
    }
    merged
}

/// Moon fog profile: 25 metres at the default 1024-voxel radius.
/// Keep the reference fixed so changing planet size scales the visible distance.
fn moon_fog_distance_m(radius_voxels: f32) -> f32 {
    25.0 * radius_voxels / 1024.0
}

#[cfg(test)]
mod tests {
    #[test]
    fn pending_rt_does_not_request_unrelated_cached_fallback() {
        use crate::rt::RenderMode;
        assert!(!super::cached_fallback_allowed(RenderMode::Rt, false, false));
        assert!(super::cached_fallback_allowed(RenderMode::Rt, true, false));
        assert!(super::cached_fallback_allowed(RenderMode::Rt, false, true));
        assert!(super::cached_fallback_allowed(RenderMode::Dda, false, false));
        assert!(super::cached_fallback_allowed(RenderMode::Standard, false, false));
    }

    #[test]
    fn resolution_budget_uses_the_whole_gpu_frame_when_available() {
        let passes = super::PassTimes { world: 10.0, composite: 1.0, ..Default::default() };
        assert_eq!(passes.budget_ms(), 11.0);
        assert_eq!(super::PassTimes { frame: 23.0, ..passes }.budget_ms(), 23.0);
    }

    #[test]
    fn coincident_lights_keep_the_brightest_level() {
        let point = glam::IVec3::new(2, 3, 4);
        let other = glam::IVec3::new(3, 3, 4);
        assert_eq!(super::merge_emitters(vec![(point, 4), (other, 7), (point, 13)]), vec![(point, 13), (other, 7)]);
        assert_eq!(super::merge_emitters(vec![(point, 4), (other, 7)]), vec![(point, 4), (other, 7)]);
    }
    #[test]
    fn moon_fog_distance_scales_with_planet_radius() {
        assert_eq!(super::moon_fog_distance_m(1024.0), 25.0);
        assert_eq!(super::moon_fog_distance_m(512.0), 12.5);
        assert_eq!(super::moon_fog_distance_m(2048.0), 50.0);
    }

    use super::*;

    #[test]
    #[ignore = "requires a native GPU; checks outlines across stepped terrain and chunk boundaries"]
    fn resource_outline_follows_patch_not_its_steps() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let sand = world.materials().require("regolith").unwrap();
        let rock = world.materials().require("anorthosite").unwrap();
        let mut origin = (world.center() + Vec3::Y * (world.radius() + 12.0)).as_ivec3();
        origin.x &= !7; // The middle of the patch crosses a small-chunk boundary.
        for x in -14_i32..=14 { for z in -14_i32..=14 {
            let y = -z.div_euclid(4); // Risers face the camera, as on the reported slope.
            world.set(origin + IVec3::new(x, y - 1, z), rock);
            world.set(origin + IVec3::new(x, y, z), sand);
        } }
        let size = 256;
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("stepped resource outline"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, texture.format(), &world);
        renderer.shadows = ShadowMode::Off;
        renderer.dust = false;
        renderer.wait_for_active_pipelines(&gpu.device);
        let camera = Camera { position: origin.as_vec3() + Vec3::new(0.0, 50.0, 50.0),
            forward: Vec3::new(0.0, -1.0, -1.0).normalize(), up: Vec3::Y, fov_y: 50f32.to_radians() };
        let mut scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: Vec3::Y,
            sun_intensity: 1.0, exposure: 1.0, sun_visibility: 0.0, earth_dir: Vec3::Z, earth_radius: 0.02,
            earth_rotation: 0.0, highlight: None, voxel_highlight: Some(sand), preview: None,
            show_flagged_chunks: false, time: 0.5, tick_alpha: 0.5 };
        for _ in 0..4 {
            renderer.sync(&gpu.device, &gpu.queue, &mut world);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (size, size), &camera, &scene);
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        let pixels = crate::read_texture_rgba8(&gpu, &texture).unwrap();
        let is_gold = |p: &[u8]| p[0] > 150 && p[0] > p[2].saturating_add(55) && p[1] > p[2].saturating_add(30);
        let total = pixels.chunks_exact(4).filter(|p| is_gold(p)).count();
        let mut inside = 0;
        // The patch's top edge projects near y=103 at this angle; sample its interior.
        for y in 115..150 { for x in 96..160 {
            let i = ((y * size + x) * 4) as usize;
            inside += usize::from(is_gold(&pixels[i..i + 4]));
        } }
        assert!(total > 20, "the patch perimeter must be visible: {total}");
        assert!(inside < 8, "internal steps or chunk boundaries were outlined: {inside} pixels");
        scene.time = 1.5; // Minimum of the two-second pulse.
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (size, size), &camera, &scene);
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let dim = crate::read_texture_rgba8(&gpu, &texture).unwrap();
        let thin = dim.chunks_exact(4).filter(|p| is_gold(p)).count();
        assert!(thin < total, "the outline width must pulse: thick {total}, thin {thin}");
    }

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
            timer.resolve_written(&mut encoder, false, true);
            assert_eq!(timer.written.get(), 0, "query mask must be per frame");
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            timer.readback.slice(..).map_async(wgpu::MapMode::Read, move |result| { tx.send(result).unwrap(); });
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            rx.recv().unwrap().unwrap();
            {
                let bytes = timer.readback.slice(..).get_mapped_range().unwrap();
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
    #[ignore = "requires a native GPU; checks the asynchronous timer queue and that profiling leaves the image unchanged"]
    fn profiling_reads_timings_without_waiting_and_keeps_the_image() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(32);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("profiling test"),
            size: wgpu::Extent3d { width: 192, height: 192, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, texture.format(), &world, gpu.pipeline_cache.clone());
        // Compare profiling only, never a cold fast fallback against a warmed full shader.
        renderer.wait_for_active_pipelines(&gpu.device);
        let aim = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 25.0);
        let camera = Camera { position: aim + Vec3::new(12.0, 10.0, 18.0),
            forward: Vec3::new(-12.0, -10.0, -18.0).normalize(), up: Vec3::Y, fov_y: 50f32.to_radians() };
        let scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: Vec3::Y, sun_intensity: 1.0, exposure: 1.0, sun_visibility: 1.0,
            earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, voxel_highlight: None, highlight: None, preview: None,
            show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5 };
        renderer.set_focus(camera.position);
        let frame = |renderer: &mut VoxelRenderer, profiling: bool| {
            renderer.set_profiling(profiling);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (192, 192), &camera, &scene);
            gpu.queue.submit([encoder.finish()]);
            // Poll without waiting, as the game does; timings arrive on later frames.
            gpu.device.poll(wgpu::PollType::Poll).unwrap();
        };
        // Keep uploads and lighting identical between the two captures. Streaming
        // during the measurement can change the scene independently of profiling.
        for _ in 0..24 {
            renderer.sync(&gpu.device, &gpu.queue, &mut world);
            frame(&mut renderer, false);
        }
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(renderer.gpu_timings().measured, 0, "nothing is read back while profiling is off");
        let off = crate::read_texture_rgba8(&gpu, &texture).unwrap();
        for _ in 0..200 {
            frame(&mut renderer, true);
            if renderer.gpu_timings().measured >= 8 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let timings = renderer.gpu_timings();
        assert!(timings.supported && timings.measured >= 8, "timings must arrive without PollType::Wait: {timings:?}");
        let latest = timings.latest.expect("a measurement");
        assert!(latest.world > 0.0 && latest.composite > 0.0, "{latest:?}");
        assert!(renderer.frame_stats().draw_calls >= 2);
        let on = crate::read_texture_rgba8(&gpu, &texture).unwrap();
        assert!(on == off, "profiling must not change the image");
        // Switching off stops the queue: the counter no longer moves and the ring drains.
        let measured = renderer.gpu_timings().measured;
        for _ in 0..10 {
            frame(&mut renderer, false);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        frame(&mut renderer, false);
        assert!(renderer.gpu_timings().measured <= measured + TIMER_RING as u32);
        let drained = renderer.gpu_timings().measured;
        for _ in 0..4 {
            frame(&mut renderer, false);
        }
        assert_eq!(renderer.gpu_timings().measured, drained);
        renderer.track_frame_time = true;
        for _ in 0..200 {
            frame(&mut renderer, false);
            if renderer.gpu_timings().measured > drained { break; }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let adaptive = renderer.gpu_timings();
        assert!(adaptive.measured > drained && adaptive.latest.unwrap().budget_ms() > 0.0);
        if gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS) {
            assert_eq!(adaptive.latest.unwrap().world, 0.0, "frame span needs no per-pass queries");
        }
    }



    #[test]
    #[ignore = "requires a native GPU; validates blue voxel grid and mode transitions"]
    fn surface_grid_overlays_voxel_faces_and_switches_off() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(32);
        let ground = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 4.0)).floor().as_ivec3();
        let material = world.materials().require("regolith").unwrap();
        for x in -8..=8 {
            for z in -8..=8 { world.set(ground + IVec3::new(x, 0, z), material); }
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("surface diagnostic regression"),
            size: wgpu::Extent3d { width: 128, height: 128, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, texture.format(), &world);
        renderer.progressive = 1;
        renderer.fog_density = 0.0;
        renderer.wait_for_active_pipelines(&gpu.device);
        let camera = Camera { position: ground.as_vec3() + Vec3::new(0.3, 12.0, 8.0),
            forward: Vec3::new(0.0, -12.0, -8.0).normalize(), up: Vec3::Y, fov_y: 50f32.to_radians() };
        let scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: Vec3::Y, sun_intensity: 1.0, exposure: 1.0, sun_visibility: 1.0,
            earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, voxel_highlight: None, highlight: None, preview: None,
            show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5 };
        let draw = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld| {
            for _ in 0..4 {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (128, 128), &camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            }
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        let normal = draw(&mut renderer, &mut world);
        let blue_pixels = |pixels: &[u8]| pixels.chunks_exact(4)
            .filter(|p| p[2] > p[0].saturating_add(40) && p[2] > p[1].saturating_add(20)).count();
        {
            renderer.surface_grid = true;
            let grid = draw(&mut renderer, &mut world);
            if let Ok(path) = std::env::var("VI_SURFACE_GRID_CAPTURE") {
                image::save_buffer(path, &grid, 128, 128, image::ColorType::Rgba8).unwrap();
            }
            assert!(blue_pixels(&grid) > blue_pixels(&normal) + 100,
                "missing blue voxel edges: normal {}, grid {}", blue_pixels(&normal), blue_pixels(&grid));
            renderer.surface_grid = false;
            let restored = draw(&mut renderer, &mut world);
            assert!(blue_pixels(&restored) < blue_pixels(&grid) - 100, "grid remains after disabling it");
        }
    }

    #[test]
    #[ignore = "requires a native GPU; validates world-space normal colours and postprocessing bypass"]
    fn normal_debug_preserves_world_space_normals_without_lighting() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(32);
        let ground = (world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 4.0)).floor().as_ivec3();
        let material = world.materials().require("regolith").unwrap();
        for x in -8..=8 {
            for z in -8..=8 { world.set(ground + IVec3::new(x, 0, z), material); }
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("surface diagnostic regression"),
            size: wgpu::Extent3d { width: 128, height: 128, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, texture.format(), &world);
        renderer.progressive = 1;
        renderer.fog_density = 0.0;
        renderer.wait_for_active_pipelines(&gpu.device);
        let camera = Camera { position: ground.as_vec3() + Vec3::new(0.3, 12.0, 8.0),
            forward: Vec3::new(0.0, -12.0, -8.0).normalize(), up: Vec3::Y, fov_y: 50f32.to_radians() };
        let scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: Vec3::Y, sun_intensity: 1.0, exposure: 1.0, sun_visibility: 1.0,
            earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, voxel_highlight: None, highlight: None, preview: None,
            show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5 };
        let draw = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld, camera: &Camera| {
            for _ in 0..4 {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (128, 128), camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            }
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        renderer.normals_debug = true;
        let geometric = draw(&mut renderer, &mut world, &camera);
        let pixel = |image: &[u8]| image[(64*128+64)*4..(64*128+64)*4+3].to_vec();
        let center = pixel(&geometric);
        assert!(center[1] > 250 && (180..=195).contains(&center[0]) && (180..=195).contains(&center[2]), "expected world +Y, got {center:?}");
        for radius in [1,2] {
            for interpolate in [false,true] {
                renderer.normals.set_settings(crate::voxel_normals::NormalSettings { strength: 1.0, filter_radius: radius, interpolation: interpolate });
                let shading = draw(&mut renderer, &mut world, &camera);
                assert_eq!(pixel(&shading), center, "flat field tilted");
            }
        }
        let rotated = Camera { position: camera.position + Vec3::new(0.2,0.0,0.0),
            forward: (camera.forward + Vec3::new(-0.01,0.0,0.0)).normalize(), ..camera };
        let moved = draw(&mut renderer, &mut world, &rotated);
        assert_eq!(pixel(&moved),center,"camera rotated world normals");
        renderer.fog_density = 0.5;
        let fogged = draw(&mut renderer, &mut world, &camera);
        assert_eq!(pixel(&fogged), center, "fog affected normal RGB");
        let edit = ground + IVec3::new(1,1,0);
        world.set(edit, material);
        let changed = draw(&mut renderer, &mut world, &camera);
        assert!(pixel(&changed)[0] < center[0]-5, "local edit did not tilt the field: {:?}",pixel(&changed));
        world.set(edit, 0);
        let restored = draw(&mut renderer, &mut world, &camera);
        assert_eq!(pixel(&restored),center,"removed voxel left a stale normal");
        renderer.set_objects(&gpu.device, &gpu.queue, &[ObjectInstance {
            center: (ground.as_vec3()+Vec3::new(0.0,4.0,0.0)).to_array(),
            block: 0.0, half_extents: [3.0;3], material: material as u32,
            rotation: Quat::IDENTITY.to_array(),
        }]);
        let object = draw(&mut renderer, &mut world, &camera);
        let object_center = pixel(&object);
        assert!(object_center[2] > object_center[1]+40,"box missing or lit instead of normal RGB: {object_center:?}");
        renderer.set_objects(&gpu.device,&gpu.queue,&[]);

        if let Ok(path) = std::env::var("VI_NORMALS_CAPTURE") {
            image::save_buffer(path, &fogged, 128, 128, image::ColorType::Rgba8).unwrap();
        }
    }

    #[test]
    #[ignore = "requires a native GPU; an edit that leaves the surface untouched must not change its normals"]
    fn hidden_edit_does_not_change_surface_normals_in_its_region() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(32);
        let surface = (world.center() + Vec3::Y * world.generator().surface_radius(Vec3::Y)).floor().as_ivec3();
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("edited normal continuity"),
            size: wgpu::Extent3d { width: 128, height: 128, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, texture.format(), &world);
        renderer.progressive = 1;
        renderer.fog_density = 0.0;
        renderer.normals_debug = true;
        renderer.wait_for_active_pipelines(&gpu.device);
        let scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: Vec3::Y, sun_intensity: 1.0, exposure: 1.0, sun_visibility: 1.0,
            earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, voxel_highlight: None, highlight: None, preview: None,
            show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5 };
        let draw = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld, camera: &Camera| {
            for _ in 0..6 {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (128, 128), camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            }
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        // Camera distances span the mid-range where voxels cover 0.15..0.65 pixel.
        let mut worst = 0usize;
        for height in [20.0f32, 40.0, 70.0, 110.0] {
            let camera = Camera { position: surface.as_vec3() + Vec3::new(0.5, height, height * 0.5),
                forward: Vec3::new(0.0, -2.0, -1.0).normalize(), up: Vec3::Y, fov_y: 50f32.to_radians() };
            let before = draw(&mut renderer, &mut world, &camera);
            // A cavity 12 voxels below the surface flags the region as edited without touching the visible surface.
            let hidden = surface - IVec3::Y * 12;
            let original = world.get(hidden);
            world.set(hidden, 0);
            let after = draw(&mut renderer, &mut world, &camera);
            world.set(hidden, original);
            draw(&mut renderer, &mut world, &camera);
            let differing = before.chunks_exact(4).zip(after.chunks_exact(4))
                .filter(|(a, b)| (0..3).any(|i| a[i].abs_diff(b[i]) > 6)).count();
            eprintln!("height {height}: {differing} of {} pixels differ by more than 6/255", 128 * 128);
            worst = worst.max(differing);
        }
        assert!(worst < 16, "an edit below the surface changed {worst} surface normals");
    }

    #[test]
    #[ignore = "requires a native GPU; rock fragments are ray marched in their own voxel grids"]
    fn debris_is_ray_marched_from_its_own_grid_and_follows_its_pose() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(32);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("debris regression"),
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
        let scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: Vec3::Y, sun_intensity: 1.0, exposure: 1.0, sun_visibility: 1.0,
            earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, voxel_highlight: None, highlight: None, preview: None,
            show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5 };
        let rock = world.materials().iter()
            .find(|m| m.state == vi_core::MaterialState::Solid).expect("a solid material").id;
        // A 6 x 6 x 6 block with one corner column removed: only a grid walk can show the notch.
        let size = glam::IVec3::splat(6);
        let mut cells = vec![rock; 216];
        for y in 0..6 { cells[5 + y * 6 + 5 * 36] = 0; }
        let shape = std::sync::Arc::new(vi_world::FragmentShape::new(size, cells, Vec::new(), world.materials(),
            vi_core::units::WORLD_VOXEL_SIZE_M).expect("shape"));
        let draw = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld| {
            for _ in 0..4 {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (256, 256), &camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            }
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        let differing = |a: &[u8], b: &[u8]| a.chunks_exact(4).zip(b.chunks_exact(4))
            .filter(|(p, q)| (0..3).any(|i| p[i].abs_diff(q[i]) > 8)).count();
        let body = |rotation: Quat| crate::DebrisBody { shape: shape.clone(), position: aim, rotation, seed: 3 };

        let empty = draw(&mut renderer, &mut world);
        assert!(renderer.debris_targets.is_none());
        assert_eq!(renderer.set_debris(&gpu.queue, &[body(Quat::IDENTITY)]), 1);
        let upright = draw(&mut renderer, &mut world);
        assert_eq!(renderer.debris_count, 1, "the fragment is inside the view");
        let covered = differing(&empty, &upright);
        eprintln!("debris covers {covered} of {} pixels", 256 * 256);
        assert!(covered > 300, "the ray-marched fragment is not visible ({covered} pixels)");
        assert_eq!(draw(&mut renderer, &mut world), upright, "the same pose must give the same image");

        // Two boxes share the grid but only the front instance owns the folded surface.
        // Project a second, smaller silhouette entirely behind the front one.
        let behind = crate::DebrisBody { position: aim + camera.forward * 60.0, ..body(Quat::IDENTITY) };
        for pair in [[body(Quat::IDENTITY), behind.clone()], [behind, body(Quat::IDENTITY)]] {
            renderer.set_debris(&gpu.queue, &pair);
            assert_eq!(draw(&mut renderer, &mut world), upright, "overlap changed the front fragment");
        }

        // Same grid, new transform: nothing is re-uploaded, the image follows the pose.
        let resident = renderer.debris_store.resident();
        renderer.set_debris(&gpu.queue, &[body(Quat::from_rotation_y(0.8))]);
        assert_eq!(renderer.debris_store.resident(), resident, "a rotation must not add grids");
        let turned = draw(&mut renderer, &mut world);
        assert!(differing(&upright, &turned) > 60, "rotating the body did not change the image");
        renderer.set_debris(&gpu.queue, &[crate::DebrisBody { position: aim + Vec3::new(6.0, 0.0, 0.0), ..body(Quat::IDENTITY) }]);
        assert!(differing(&upright, &draw(&mut renderer, &mut world)) > 300, "moving the body did not move the image");

        renderer.set_debris(&gpu.queue, &[]);
        assert_eq!(draw(&mut renderer, &mut world), empty, "removing the body must restore the scene");
        assert!(renderer.debris_targets.is_none());
        if let Ok(path) = std::env::var("VI_DEBRIS_CAPTURE") { std::fs::write(path, upright).unwrap(); }
    }

    #[test]
    #[ignore = "requires a native GPU; prints the frame cost of ray-marched rock fragments (VI_DEBRIS_COST=1)"]
    fn debris_pass_cost_with_zero_and_many_bodies() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(32);
        let (w, h) = (1280u32, 720u32);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("debris cost"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, texture.format(), &world);
        let aim = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 8.0);
        let camera = Camera { position: aim + Vec3::new(10.0, 10.0, 20.0),
            forward: Vec3::new(-10.0, -10.0, -20.0).normalize(), up: Vec3::Y, fov_y: 70f32.to_radians() };
        let scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: Vec3::Y, sun_intensity: 1.0, exposure: 1.0, sun_visibility: 1.0,
            earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, voxel_highlight: None, highlight: None, preview: None,
            show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5 };
        let rock = world.materials().iter().find(|m| m.state == vi_core::MaterialState::Solid).expect("solid").id;
        // A lumpy 10-voxel blob: about 500 solid cells of a 10^3 grid.
        let size = glam::IVec3::splat(10);
        let mut cells = vec![0u8; 1000];
        for z in 0..10 { for y in 0..10 { for x in 0..10 {
            let d = (glam::Vec3::new(x as f32, y as f32, z as f32) + 0.5 - 5.0).length();
            if d < 5.0 - 0.7 * ((x * 7 + y * 3 + z * 5) % 3) as f32 { cells[x + y * 10 + z * 100] = rock; }
        } } }
        let shape = std::sync::Arc::new(vi_world::FragmentShape::new(size, cells, Vec::new(), world.materials(),
            vi_core::units::WORLD_VOXEL_SIZE_M).expect("shape"));
        // Grid spacing, voxels: 2.2 packs the 10-voxel bodies into a heavily overlapping worst case,
        // 14 keeps them apart.
        let spacing = std::env::var("VI_DEBRIS_SPACING").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(2.2);
        let bodies = |n: usize| -> Vec<crate::DebrisBody> { (0..n).map(|i| {
            let (col, row) = ((i % 16) as f32 - 7.5, (i / 16) as f32 - 3.5);
            crate::DebrisBody { shape: shape.clone(),
                position: aim + Vec3::new(col * spacing, row * spacing, (i % 5) as f32 * 1.5),
                rotation: Quat::from_euler(glam::EulerRot::XYZ, i as f32 * 0.7, i as f32 * 1.3, i as f32 * 0.4), seed: i as u32 }
        }).collect() };
        let mut frame_ms = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld| {
            let mut run = |count: usize| {
                let started = std::time::Instant::now();
                for _ in 0..count {
                    renderer.sync(&gpu.device, &gpu.queue, world);
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (w, h), &camera, &scene);
                    gpu.queue.submit([encoder.finish()]);
                    gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                }
                started.elapsed().as_secs_f64() * 1000.0 / count as f64
            };
            run(40);
            run(20)
        };
        let base = frame_ms(&mut renderer, &mut world);
        eprintln!("debris cost @ {w}x{h}: 0 bodies {base:.2} ms/frame");
        for n in [1usize, 16, 64, 128] {
            renderer.set_debris(&gpu.queue, &bodies(n));
            let ms = frame_ms(&mut renderer, &mut world);
            eprintln!("debris cost @ {w}x{h}: {n:>3} bodies ({} in view) {ms:.2} ms/frame, +{:.2} ms", renderer.debris_count, ms - base);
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
        let scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: Vec3::Y, sun_intensity: 1.0, exposure: 1.0, sun_visibility: 1.0,
            earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, voxel_highlight: None, highlight: None, preview: None,
            show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5 };
        renderer.set_objects(&gpu.device, &gpu.queue, &[ObjectInstance {
            center: aim.to_array(), block: 0.0, half_extents: [4.0; 3],
            material: world.materials().require("regolith").unwrap() as u32,
            rotation: Quat::IDENTITY.to_array(),
        }]);
        let draw = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld| {
            for _ in 0..4 {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (256, 256), &camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            }
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        renderer.wireframe = true;
        // With no separate scene objects nothing is drawn: terrain has no triangles.
        renderer.set_objects(&gpu.device, &gpu.queue, &[]);
        let off = draw(&mut renderer, &mut world);
        assert_eq!(off.chunks_exact(4).filter(|p| p[0] > 180).count(), 0,
            "Off must not draw terrain triangles");
        renderer.set_objects(&gpu.device, &gpu.queue, &[ObjectInstance {
            center: aim.to_array(), block: 0.0, half_extents: [4.0; 3],
            material: world.materials().require("regolith").unwrap() as u32,
            rotation: Quat::IDENTITY.to_array(),
        }]);
        let wire = draw(&mut renderer, &mut world);
        assert!(wire.chunks_exact(4).all(|p| p[0] == p[1] && p[1] == p[2]), "wireframe contains material or sky colors");
        assert!(wire.chunks_exact(4).filter(|p| p[0] > 180).count() > 100, "no visible triangle edges");
        assert!(wire.chunks_exact(4).filter(|p| p[0] < 10).count() > 1000, "triangle interiors must remain transparent");
        renderer.progressive = PROGRESSIVE_SAMPLES;
        renderer.fog_density = 1.0;
        let smooth_wire = draw(&mut renderer, &mut world);
        assert!(smooth_wire.chunks_exact(4).all(|p| p[0] == p[1] && p[1] == p[2]));
        assert!(smooth_wire.chunks_exact(4).filter(|p| p[0] > 180).count() > 100,
            "Off must retain wireframe for separate scene objects");
        let draw_radius = renderer.object_draw_radius;
        renderer.object_draw_radius = 0.0;
        let culled_wire = draw(&mut renderer, &mut world);
        assert_eq!(renderer.instance_count, 0, "changing radius must invalidate the stationary object view");
        assert_ne!(culled_wire, smooth_wire, "distant building edges must disappear");
        renderer.object_draw_radius = draw_radius;
        assert_eq!(draw(&mut renderer, &mut world), smooth_wire, "increasing radius must restore buildings");
        renderer.wireframe = false;
        renderer.progressive = 1;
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
    fn cached_particle_payload_matches_old_draw_order_bytes_and_visibility() {
        let flights:Vec<_>=(0..24_000).map(|i| {
            let pos=Vec3::new((i%31) as f32-15.0,(i%19) as f32-9.0,if i%17==0{-20.0}else if i%23==0{10_000.0}else{(i%130) as f32+8.0});
            Flight {from:pos,to:pos+Vec3::new(0.25,0.5,0.75),material:(i%11) as u8,
                age:(i%4) as u16,duration:1+(i%7) as u16,hides_destination:false,
                tag:if i%11==0{vi_world::FLIGHT_TAG_ROCKET}else{0},radius:if i%79==0{1.5+(i%9) as f32}else{0.0},source_normal:Vec3::new(0.2,-0.6,0.3)}
        }).collect();
        let reference=|view:&ParticleView,alpha:f32| {
            let mut selected:Vec<_>=flights.iter().filter(|f|view.visible(f,alpha)).collect();
            selected.sort_by_key(|f|if f.radius>0.0{sand_ball_vertices(f.radius)}else{0});
            let cubes=selected.iter().take_while(|f|f.radius==0.0).count() as u32;
            let mut ranges:Vec<(u32,std::ops::Range<u32>)>=Vec::new();
            for (i,f) in selected.iter().enumerate().skip(cubes as usize) {
                let vertices=sand_ball_vertices(f.radius);
                if let Some((_,range))=ranges.last_mut().filter(|(v,_)|*v==vertices){range.end=i as u32+1;}
                else{ranges.push((vertices,i as u32..i as u32+1));}
            }
            (selected.into_iter().map(|f|pack_flight(*f)).collect::<Vec<_>>(),cubes,ranges)
        };
        let start=std::time::Instant::now();let mut cached=Vec::new();prepare_flight_candidates(&mut cached,&flights);let prep_ms=start.elapsed().as_secs_f64()*1000.0;
        let mut instances=Vec::new();let mut ranges=Vec::new();let mut old_times=Vec::new();let mut new_times=Vec::new();
        for i in 0..16 {
            let camera=Camera {position:Vec3::new(i as f32*0.1,0.0,i as f32*0.2),forward:Vec3::new(0.02*i as f32,0.0,1.0),up:Vec3::Y,fov_y:70f32.to_radians()};
            let view=ParticleView::new(&camera,1080);let alpha=i as f32/15.0;
            let start=std::time::Instant::now();let (old,cubes,old_ranges)=reference(&view,alpha);old_times.push(start.elapsed().as_secs_f64()*1000.0);
            let start=std::time::Instant::now();let new_cubes=select_particle_instances(&cached,&view,alpha,&mut instances,&mut ranges);new_times.push(start.elapsed().as_secs_f64()*1000.0);
            assert_eq!(new_cubes,cubes);assert_eq!(ranges,old_ranges);
            assert_eq!(bytemuck::cast_slice::<_,u8>(&old),bytemuck::cast_slice::<_,u8>(&instances));
        }
        old_times.sort_by(f64::total_cmp);new_times.sort_by(f64::total_cmp);
        eprintln!("24000 mixed flight candidates, 16 CPU-only frames: old p50 {:.3}ms p95 {:.3}ms; cached p50 {:.3}ms p95 {:.3}ms + {:.3}ms once per flight version; all instance bytes/order identical",old_times[8],old_times[15],new_times[8],new_times[15],prep_ms);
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
            sun_dir: Vec3::Y, sun_intensity: 1.0, exposure: 1.0, sun_visibility: 0.0, earth_dir: Vec3::Z,
            earth_radius: 0.02, earth_rotation: 0.0, voxel_highlight: None, highlight: None, preview: None, show_flagged_chunks: false,
            time: 0.0, tick_alpha: 0.5,
        };
        let draw = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld, frames: u32| {
            renderer.wait_for_active_pipelines(&gpu.device);
            for _ in 0..frames {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (width, height), &camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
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
            sun_dir: Vec3::Y, sun_intensity: 1.0, exposure: 1.0, sun_visibility: 0.0, earth_dir: Vec3::Z,
            earth_radius: 0.02, earth_rotation: 0.0, voxel_highlight: None, highlight: None, preview: None, show_flagged_chunks: false,
            time: 0.0, tick_alpha: 0.5,
        };
        let draw = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld, scene: &SceneParams| {
            renderer.wait_for_active_pipelines(&gpu.device);
            for _ in 0..32 {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (width, height), &camera, scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            }
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        let capture = std::env::var("VI_DUST_CAPTURE").ok().map(std::path::PathBuf::from);
        if let Some(dir) = &capture { std::fs::create_dir_all(dir).unwrap(); }
        for mode in [1, PROGRESSIVE_SAMPLES, 2, 4] { for smooth in [false] {
            renderer.progressive = mode;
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
        let view = glam::camera::rh::view::look_to_mat4(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let aspect = internal.0 as f32 / internal.1 as f32;
        let view_proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(75f32.to_radians(), aspect, NEAR) * view;
        let rects = edit_rects(&[(0, 1)], dims, camera, view_proj, internal);
        assert!(!rects.is_empty());
        let centre = (internal.0 / 2, internal.1 / 2);
        assert!(rects.iter().any(|&[x, y, w, h]| (x..x + w).contains(&centre.0) && (y..y + h).contains(&centre.1)));
        let area: u32 = rects.iter().map(|r| r[2] * r[3]).sum();
        assert!(area < internal.0 * internal.1 / 8, "a small chunk must not retrace the screen: {area}");
        // Behind the camera: nothing to retrace.
        let behind = Vec3::new(4.0, 4.0, -64.0);
        assert!(edit_rects(&[(0, 1)], dims, behind, view_proj, internal).is_empty());
        // Same depth as the eye, but fully off to its right. Check both
        // a distant region and a single chunk within the camera's region.
        let eye = Vec3::splat(4.0);
        assert!(edit_rects(&[(3, u64::MAX)], dims, eye, view_proj, internal).is_empty());
        assert!(edit_rects(&[(0, 1 << 3)], dims, eye, view_proj, internal).is_empty());
        assert_eq!(edit_rects(&[(12, 1), (0, 1)], dims, camera, view_proj, internal), rects);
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
            sun_intensity: 1.0, exposure: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02, earth_rotation: 0.0,
            voxel_highlight: None, highlight: None,
            preview: None,
            show_flagged_chunks: false,
            time: 0.0,
            tick_alpha: 1.0,
        };
        let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, format, &world);
        let draw = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld, camera: &Camera| {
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
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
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
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            rx.recv().unwrap().unwrap();
            let data = buffer.slice(..).get_mapped_range().unwrap().to_vec();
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
            // Clipmap updates are spread over frames; compare once both have caught up.
            for _ in 0..8 { draw(&mut renderer, &mut world, &camera); }
            let incremental = read(&renderer);
            let mut fresh = VoxelRenderer::new(&gpu.device, &gpu.queue, format, &world);
            for _ in 0..8 { draw(&mut fresh, &mut world, &camera); }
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
            sun_intensity: 1.0, exposure: 1.0,
            sun_visibility: 0.0,
            earth_dir: Vec3::Z,
            earth_radius: 0.02, earth_rotation: 0.0,
            voxel_highlight: None, highlight: None,
            preview: None,
            show_flagged_chunks: false,
            time: 0.0,
            tick_alpha: 1.0,
        };
        let draw = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld, offset: Vec3| {
            let camera = Camera {
                position: world.center() + offset,
                forward: -Vec3::Y,
                up: Vec3::Z,
                fov_y: 70f32.to_radians(),
            };
            renderer.sync(&gpu.device, &gpu.queue, world);
            // A cold fast fallback would draw black instead of the ray-cost view.
            renderer.wait_for_active_pipelines(&gpu.device);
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
        // The first frames upload and refine the view (empty, then coarse, then exact); the
        // invariant below concerns camera motion after that.
        for _ in 0..8 {
            draw(&mut renderer, &mut world, Vec3::new(0.0, 100.0, 0.0));
        }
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
        // Uploads and detail refinement lag edits by a few frames; compare the settled image.
        let settled = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld, offset: Vec3| {
            for _ in 0..4 { draw(renderer, world, offset); }
            draw(renderer, world, offset)
        };
        // Simulation can load every surface region; that must not force orbital LOD0.
        for i in 0..world.chunk_count() {
            world.materialize(i);
        }
        let pixels = settled(&mut renderer, &mut world, Vec3::new(0.0, 300.0, 0.0));
        let p = &pixels[(64 * 128 + 64) * 4..][..4];
        assert!(
            p[2] > p[1],
            "distant resident terrain used exact voxels: {p:?}"
        );
        // Camera inside connected voxels: neither the containing voxel nor internal
        // solid/solid faces may obscure the sky: the world is not traced there, so the pixel is
        // the dark sky rather than green or blue terrain. A wall beyond an air gap must remain.
        let eye = Vec3::new(180.5, 16.5, 0.5);
        let cell = (world.center() + eye).floor().as_ivec3();
        let rock = world.materials().require("basalt").unwrap();
        for depth in 0..3 { world.set(cell - IVec3::Y * depth, rock); }
        let pixels = settled(&mut renderer, &mut world, eye);
        let p = &pixels[(64 * 128 + 64) * 4..][..4];
        assert!(p[1] < 32 && p[2] < 32, "initial solid volume obscured sky: {p:?}");
        world.set(cell - IVec3::Y * 5, rock);
        // From inside the gap (air, so the world is traced) the wall below must be hit.
        let pixels = settled(&mut renderer, &mut world, eye - Vec3::Y * 3.0);
        let p = &pixels[(64 * 128 + 64) * 4..][..4];
        assert!(p[1] > p[0] && p[1] > p[2], "wall after air gap was skipped: {p:?}");
        for offset in 0..2 {
            let index = world.chunk_index((cell >> 5) - IVec3::Y * offset).unwrap();
            world.put_chunk(index, vi_world::Chunk::Uniform(rock));
            world.mark_dirty(index, u64::MAX);
        }
        let pixels = settled(&mut renderer, &mut world, eye);
        let p = &pixels[(64 * 128 + 64) * 4..][..4];
        assert!(p[1] < 32 && p[2] < 32, "uniform solid volume obscured sky: {p:?}");

    }

    #[test]
    fn ore_light_colour_in_shader_matches_the_material() {
        let materials = vi_world::test_util::load_materials();
        let c = materials.get(materials.require("kreep_ore").unwrap()).color;
        let wanted = format!("vec3f({:.2}, {:.2}, {:.2})", c[0], c[1], c[2]);
        assert!(
            include_str!("shaders/material_detail.wgsl").contains(&format!("ORE_LIGHT_COLOR: vec3f = {wanted}")),
            "ORE_LIGHT_COLOR must be {wanted}"
        );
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
            let flag = material_render_flag(materials.get(materials.require(name).unwrap()));
            assert!(flag <= -1.0 && flag > -1.5, "{name}: {flag}");
        }
        for (name, look) in [("regolith", 0.0), ("basalt", 1.0), ("ice", 2.0), ("kreep_ore", 3.0)] {
            let flag = material_render_flag(materials.get(materials.require(name).unwrap()));
            assert_eq!(flag, -1.0 - look / 16.0, "{name}");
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
    fn object_draw_radius_culls_distant_bounds_and_keeps_intersections() {
        let projection = glam::camera::rh::proj::directx::perspective_infinite_reverse(90f32.to_radians(), 1.0, NEAR);
        let objects = [
            box_at(Vec3::new(0.0, 0.0, -8.0), Vec3::ONE),
            box_at(Vec3::new(0.0, 0.0, -11.0), Vec3::ONE),
            box_at(Vec3::new(0.0, 0.0, -14.0), Vec3::ONE),
        ];
        let (visible, _) = visible_objects(&objects, Vec3::ZERO, projection, 10.0);
        assert_eq!(visible.len(), 2, "keep bounds intersecting the draw radius");
        let (visible, _) = visible_objects(&objects, Vec3::ZERO, projection, 5.0);
        assert!(visible.is_empty(), "radius changes must cull without moving the camera");
    }

    #[test]
    fn distant_meteor_wake_is_visible_beyond_ordinary_object_range() {
        let projection = glam::camera::rh::proj::directx::perspective_infinite_reverse(90f32.to_radians(), 1.0, NEAR);
        let metre = vi_core::units::VOXELS_PER_METRE;
        let near = box_at(Vec3::NEG_Z * 240.0 * metre, Vec3::splat(metre));
        let far = box_at(Vec3::NEG_Z * 450.0 * metre, Vec3::splat(metre));
        let flag = ObjectInstance::METEOR | (2 << ObjectInstance::METEOR_PLASMA_SHIFT);
        let objects = [
            near,
            ObjectInstance { material: near.material | flag, ..near },
            ObjectInstance { material: far.material | flag, ..far },
        ];
        assert!(!objects[0].uses_object_pass());
        assert!(objects[1].uses_object_pass() && objects[2].uses_object_pass());
        assert!(!objects[1].block.is_sign_negative(), "meteor uses the depth-tested world pass, not the marker overlay");
        let (visible, _) = visible_objects(&objects, Vec3::ZERO, projection, 64.0 * metre);
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].center, near.center);
        assert_eq!(visible[0].material & flag, flag);
    }

    #[test]
    fn object_culling_keeps_intersections_and_skips_camera_inside() {
        let projection = glam::camera::rh::proj::directx::perspective_infinite_reverse(90f32.to_radians(), 1.0, NEAR);
        let objects = [
            box_at(Vec3::new(0.0, 0.0, -5.0), Vec3::ONE),
            box_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ONE),
            box_at(Vec3::new(20.0, 0.0, -5.0), Vec3::ONE),
            box_at(Vec3::new(6.0, 0.0, -5.0), Vec3::splat(2.0)),
            box_at(Vec3::ZERO, Vec3::ONE),
        ];
        let (visible, outside) = visible_objects(&objects, Vec3::ZERO, projection, f32::INFINITY);
        assert_eq!(outside, 2, "keep the box crossing the side plane");
        assert_eq!(visible.len(), 2);
        assert_eq!(visible[0].center, objects[0].center, "nearer boxes first");
        assert!(visible.iter().all(|o| o.center != objects[4].center), "camera-containing box must not be rendered");
        assert!(visible.iter().all(|o| o.material & 255 == 7));
    }

    #[test]
    fn object_culling_skips_rotated_containing_boxes_but_keeps_near_intersections() {
        let projection = glam::camera::rh::proj::directx::perspective_infinite_reverse(90f32.to_radians(), 1.0, NEAR);
        let mut enclosing = box_at(Vec3::ZERO, Vec3::new(2.0, 1.0, 0.5));
        enclosing.rotation = Quat::from_rotation_y(0.7).to_array();
        let (visible, _) = visible_objects(&[enclosing], Vec3::new(0.1, 0.0, 0.0), projection, f32::INFINITY);
        assert!(visible.is_empty());
        let near = box_at(Vec3::new(0.0, 0.0, -1.0 - NEAR * 0.5), Vec3::ONE);
        let (visible, outside) = visible_objects(&[near], Vec3::ZERO, projection, f32::INFINITY);
        assert_eq!(visible.len(), 1, "an outside camera must still see the box");
        assert_eq!(outside, 0, "near-plane intersection uses the full-box fallback");
    }

    #[test]
    fn object_face_selection_uses_rotated_local_camera_and_relative_coordinates() {
        let position = Vec3::splat(1_000_000.0);
        let mut object = box_at(position + Vec3::new(0.0, 0.0, -10.0), Vec3::splat(0.5));
        object.rotation = Quat::from_rotation_y(90f32.to_radians()).to_array();
        let projection = glam::camera::rh::proj::directx::perspective_infinite_reverse(90f32.to_radians(), 1.0, NEAR);
        let (visible, outside) = visible_objects(&[object], position, projection, f32::INFINITY);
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
            crate::shader_src::COMMON,
            r#"
            @compute @workgroup_size(64)
            fn probe(@builtin(global_invocation_id) tid: vec3u) {
                // Threads past 96 all request one region, like a screen full of pixels on one wall.
                let i = select(5u, 43u + tid.x * 65536u, tid.x < 96u);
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
            .get_mapped_range_mut().unwrap()
            .copy_from_slice(bytemuck::bytes_of(&frame));
        uniforms.unmap();
        let feedback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test feedback"),
            size: FEEDBACK_WORDS as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        // request_detail looks the region up in the octree; zeroed nodes mean "no procedural shortcut".
        let nodes = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test nodes"),
            size: 1 << 20,
            usage: wgpu::BufferUsages::STORAGE,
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
                    binding: 1,
                    resource: nodes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: nodes.as_entire_binding(),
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
            pass.dispatch_workgroups(64, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&feedback, 0, &readback, 0, feedback.size());
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).unwrap();
        });
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let data = readback.slice(..).get_mapped_range().unwrap();
        let slots: Vec<u32> = bytemuck::cast_slice::<u8, u32>(&data)
            .iter()
            .copied()
            .filter(|&id| id != 0)
            .collect();
        let found: std::collections::HashSet<u32> = slots.iter().copied().collect();
        assert_eq!(slots.len(), found.len(), "a repeated request must not take a second slot");
        assert_eq!(
            found.len(),
            97,
            "visible regions must not alias every 65536 addresses"
        );
        assert!(found.contains(&6), "the region requested by 4000 threads is kept");
        for i in 0..96 {
            assert!(found.contains(&(44 + i * 65536)));
        }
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
            helmet_visible: false, flashlight: false, sun_dir: Vec3::Y, sun_intensity: 1.0, exposure: 1.0, sun_visibility: 0.0,
            earth_dir: -Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, voxel_highlight: None, highlight: None, preview: None,
            show_flagged_chunks: false, time: 0.0, tick_alpha: 0.0,
        };
        let draw = |renderer: &mut VoxelRenderer, scene: &SceneParams| {
            renderer.wait_for_active_pipelines(&gpu.device);
            renderer.sync(&gpu.device, &gpu.queue, &mut world);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (320, 180), &camera, scene);
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        let mut draw = draw;
        let clear = draw(&mut renderer, &scene);
        scene.helmet_visible = true;
        let helmet = draw(&mut renderer, &scene);
        let pixel = |image: &[u8], x: usize, y: usize| image[(y * 320 + x) * 4..(y * 320 + x) * 4 + 3].to_vec();
        for y in [0, 179] {
            for x in [0, 160, 319] {
                assert!(pixel(&helmet, x, y).iter().zip(pixel(&clear, x, y)).all(|(&a, b)| a.abs_diff(b) < 70),
                    "rim obscures the view at {x},{y}");
            }
        }
        assert!(pixel(&helmet, 160, 90).iter().zip(pixel(&clear, 160, 90)).all(|(&a, b)| a.abs_diff(b) < 12), "glass obscures the centre");
        renderer.render_scale = 0.5;
        let scaled = draw(&mut renderer, &scene);
        for y in [2, 177] {
            for x in [0, 160, 319] {
                assert!(pixel(&helmet, x, y).iter().zip(pixel(&scaled, x, y)).all(|(&a, b)| a.abs_diff(b) < 12),
                    "render scale expands the rim at {x},{y}");
            }
        }
        renderer.render_scale = 1.0;
        scene.helmet_visible = false;
        assert_eq!(clear, draw(&mut renderer, &scene), "helmet left a trace after being hidden");

        // Compare against the same lit sky without glass: the sun's own glare must
        // not count as a visor reflection. Moving the light must move the glint.
        let mut peaks = Vec::new();
        for x in [-0.45, 0.45, 0.0] {
            scene.sun_dir = Vec3::new(x, 0.25, 1.0).normalize();
            scene.sun_visibility = 1.0;
            scene.helmet_visible = false;
            let background = draw(&mut renderer, &scene);
            scene.helmet_visible = true;
            let lit = draw(&mut renderer, &scene);
            let mut peak = (0i32, 0usize);
            let mut bright_pixels = 0;
            for y in 30..150 {
                for x in 20..300 {
                    let i = (y * 320 + x) * 4;
                    let gain = lit[i] as i32 - background[i] as i32;
                    if gain > 25 { bright_pixels += 1; }
                    if gain > peak.0 { peak = (gain, x); }
                }
            }
            assert!(peak.0 > 30, "sunlight produces no visible visor glint: {peak:?}");
            assert!(bright_pixels < 320 * 180 / 20,
                "visor reflection washes out the view: {bright_pixels} bright pixels");
            peaks.push(peak.1);
            if let Ok(dir) = std::env::var("VI_HELMET_CAPTURE") {
                std::fs::create_dir_all(&dir).unwrap();
                image::save_buffer(std::path::Path::new(&dir).join(format!("visor-{}.png", peaks.len())),
                    &lit, 320, 180, image::ColorType::Rgba8).unwrap();
            }
        }
        assert!(peaks[0].abs_diff(peaks[1]) > 40, "visor glint did not follow the light: {peaks:?}");
    }

    /// Exact frames of every deterministic mode for shader refactors: run once with
    /// `VI_SHADER_REFERENCE_WRITE=1` before a change, then without it to compare byte for byte.
    /// Budgeted Samples is left out: its batch sizes follow GPU timing.
    #[test]
    #[ignore = "requires a native GPU and VI_SHADER_REFERENCE=<directory>"]
    fn shader_reference_images() {
        // A comparison tool, not a regression test: without a reference directory there is nothing to compare.
        let Some(dir) = std::env::var_os("VI_SHADER_REFERENCE").map(std::path::PathBuf::from) else {
            eprintln!("VI_SHADER_REFERENCE is not set; skipping");
            return;
        };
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
            sun_dir: Vec3::new(-0.5, 0.7, 0.4).normalize(), sun_intensity: 1.0, exposure: 1.0,
            sun_visibility: 0.0, earth_dir: Vec3::Z, earth_radius: 0.02, earth_rotation: 0.0, voxel_highlight: None, highlight: None,
            preview: None, show_flagged_chunks: false, time: 0.0, tick_alpha: 0.5,
        };
        let mut object = box_at(aim + Vec3::new(-5.0, 2.0, -3.0), Vec3::splat(2.0));
        object.material = world.materials().require("rocket_blue").unwrap() as u32;
        renderer.set_objects(&gpu.device, &gpu.queue, &[object]);
        world.fly(base + IVec3::new(-3, 14, 2), base + IVec3::new(-3, 12, 2), rock, u16::MAX);
        let draw = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld, frames: u32| {
            renderer.wait_for_active_pipelines(&gpu.device);
            for _ in 0..frames {
                renderer.sync(&gpu.device, &gpu.queue, world);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (width, height), &camera, &scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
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
        for smooth in [false] {
            for (label, progressive, split) in [("full", 1, false), ("2x2", 2, false), ("4x4", 4, false), ("split", PROGRESSIVE_SAMPLES, true)] {
                for shadows in [ShadowMode::Hard, ShadowMode::Off] {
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
        // Edited tiles of 2x2/4x4 history are traced at full resolution in the same frame.
        renderer.shadows = ShadowMode::Hard;
        for smooth in [false] {
            for progressive in [2, 4] {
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

    /// Diagnostic frames of building blocks standing on regolith, one with a boulder against
    /// its wall, with and without Smooth; raw RGBA written to `VI_JOIN_CAPTURE=<directory>`.

    fn flight(radius: f32) -> Flight {
        Flight { from: Vec3::ZERO, to: Vec3::ZERO, material: 1, age: 0,
            duration: 1, hides_destination: false, tag: 0, radius, source_normal: Vec3::ZERO }
    }

    #[test]
    fn flight_normal_packing_preserves_sign_and_tag_without_changing_stride() {
        let packed = flight_normal_and_tag(Vec3::new(-1.0, 0.0, 0.5), 2);
        assert_eq!(packed.to_le_bytes(), [129, 0, 64, 2]);
        assert_eq!(flight_normal_and_tag(Vec3::ZERO, 2), 2 << 24);
        assert_eq!(std::mem::size_of::<GpuFlight>(), 48);
    }

    #[test]
    #[ignore = "requires Vulkan; compares GPU particle pass with and without source normals"]
    fn flying_particle_source_normal_and_gpu_cost() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let material = world.materials().require("regolith").unwrap();
        let eye = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0);
        let mut camera = Camera { position: eye, forward: Vec3::Z, up: Vec3::Y, fov_y: 60f32.to_radians() };
        let size = (960, 540);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("particle source normal benchmark"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, texture.format(), &world, gpu.pipeline_cache.clone());
        renderer.progressive = 1;
        renderer.render_mode = crate::rt::RenderMode::Standard;
        renderer.render_scale = 1.0;
        renderer.exact_voxels = false;
        renderer.flat_shading = false;
        renderer.gi = false;
        renderer.taa = false;
        renderer.dust = false;
        renderer.normals.set_settings(crate::voxel_normals::NormalSettings { strength: 1.0, filter_radius: 1, interpolation: true });
        renderer.set_profiling(true);
        renderer.blocking_timer_readback = true;
        let scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: -Vec3::Z,
            sun_intensity: 1.0, exposure: 1.0, sun_visibility: 0.0, earth_dir: Vec3::Y, earth_radius: 0.02,
            earth_rotation: 0.0, voxel_highlight: None, highlight: None, preview: None, show_flagged_chunks: false,
            time: 0.0, tick_alpha: 0.5 };
        let draw = |renderer: &mut VoxelRenderer, camera: &Camera| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, size, camera, &scene);
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let times = renderer.read_pass_times(&gpu.device).unwrap();
            (times.particles, times.frame)
        };
        let particle = |offset: Vec3, source_normal| {
            let from = eye + offset;
            Flight { from, to: from + Vec3::X, material, source_normal, ..flight(0.0) }
        };
        renderer.wait_for_active_pipelines(&gpu.device);
        for has_normal in [false, true, true, false] {
            let source_normal = if has_normal { Vec3::X } else { Vec3::ZERO };
            world.set_flights((-9..9).flat_map(|y| (-16..16).map(move |x|
                particle(Vec3::new(x as f32 * 1.25, y as f32 * 1.25, 20.0), source_normal))).collect());
            renderer.sync(&gpu.device, &gpu.queue, &mut world);
            let (mut gpu_ms, mut frame_ms): (Vec<_>, Vec<_>) =
                (0..80).map(|_| draw(&mut renderer, &camera)).skip(16).unzip();
            assert_eq!(renderer.opaque_particles(), 576, "matched submitted particle count");
            assert!(gpu_ms.iter().chain(&frame_ms).all(|t| t.is_finite() && *t > 0.0),
                "benchmark needs valid nonzero native GPU timestamps");
            gpu_ms.sort_by(f32::total_cmp);
            frame_ms.sort_by(f32::total_cmp);
            println!("576 submitted grains, frozen world, 960x540, source_normal={has_normal}, GPU particle p50 {:.3} ms p95 {:.3} ms, GPU frame p50 {:.3} ms p95 {:.3} ms",
                (gpu_ms[31] + gpu_ms[32]) * 0.5, gpu_ms[60], (frame_ms[31] + frame_ms[32]) * 0.5, frame_ms[60]);
        }

        renderer.normals_debug = true;
        renderer.wait_for_active_pipelines(&gpu.device);
        let mut sample = particle(Vec3::new(-1.0, -0.5, 6.0), Vec3::X);
        // Full source normals are constant across camera moves. Test both signed directions,
        // zero/partial strength and the independent flat shading diagnostic.
        let srgb = |x: f32| ((if x <= 0.0031308 { 12.92 * x } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }) * 255.0).round() as u8;
        for (height, source, strength, flat, expected) in [
            (0.0, Vec3::X, 1.0, false, Vec3::X),
            (5.0, Vec3::NEG_X, 1.0, false, Vec3::NEG_X),
            (5.0, Vec3::X, 0.0, false, Vec3::NEG_Z),
            (5.0, Vec3::X, 0.5, false, (Vec3::X + Vec3::NEG_Z).normalize()),
            (5.0, Vec3::X, 1.0, true, Vec3::NEG_Z),
        ] {
            sample.from.y = eye.y - 0.5 + height;
            sample.to.y = sample.from.y;
            sample.source_normal = source;
            camera.position = eye + Vec3::Y * height;
            renderer.flat_shading = flat;
            renderer.normals.set_settings(crate::voxel_normals::NormalSettings { strength, filter_radius: 1, interpolation: true });
            world.set_flights(vec![sample]);
            renderer.sync(&gpu.device, &gpu.queue, &mut world);
            draw(&mut renderer, &camera);
            let rgba = crate::read_texture_rgba8(&gpu, &texture).unwrap();
            let center = ((size.1 / 2 * size.0 + size.0 / 2) * 4) as usize;
            let actual: [u8; 3] = rgba[center..center + 3].try_into().unwrap();
            let expected = (expected * 0.5 + Vec3::splat(0.5)).to_array().map(srgb);
            assert!(actual.into_iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 6),
                "launch normal at height {height}, source {source}, strength {strength}, flat {flat}: {actual:?} != {expected:?}");
        }
    }
    #[test]
    #[ignore = "requires Vulkan; compares particle overdraw orders with unchanged visible geometry"]
    fn overlapping_particle_depth_order_keeps_the_image_and_bounds_gpu_work() {
        let gpu=pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(),None)).unwrap();
        let mut world=vi_world::test_util::small_world(64);
        let material=world.materials().require("regolith").unwrap();
        let eye=world.center()+Vec3::Y*(world.generator().surface_radius(Vec3::Y)+20.0);
        let camera=Camera { position:eye, forward:Vec3::Z, up:Vec3::Y, fov_y:60f32.to_radians() };
        let texture=gpu.device.create_texture(&wgpu::TextureDescriptor {
            label:Some("particle overdraw regression"),size:wgpu::Extent3d {width:256,height:256,depth_or_array_layers:1},
            mip_level_count:1,sample_count:1,dimension:wgpu::TextureDimension::D2,format:wgpu::TextureFormat::Rgba8UnormSrgb,
            usage:wgpu::TextureUsages::RENDER_ATTACHMENT|wgpu::TextureUsages::COPY_SRC,view_formats:&[],
        });
        let target=texture.create_view(&Default::default());
        let mut renderer=VoxelRenderer::new(&gpu.device,&gpu.queue,texture.format(),&world);
        renderer.progressive=1;
        renderer.dust=false;
        renderer.set_profiling(true);
        renderer.blocking_timer_readback=true;
        renderer.wait_for_active_pipelines(&gpu.device);
        let scene=SceneParams {helmet_visible:false,flashlight:false,sun_dir:Vec3::new(0.0,1.0,-1.0).normalize(),
            sun_intensity:1.0, exposure: 1.0,sun_visibility:0.0,earth_dir:Vec3::Z,earth_radius:0.02,earth_rotation:0.0,
            voxel_highlight:None,highlight:None,preview:None,show_flagged_chunks:false,time:0.0,tick_alpha:0.5};
        let mut images=Vec::new();
        for reverse in [true,false] {
            let mut flights:Vec<_>=(0..256).map(|i| {
                let from=eye+Vec3::new(-0.5,-0.5,2.0+i as f32/256.0);
                Flight {from,to:from,material,age:0,duration:1,hides_destination:false,tag:0,radius:0.0,source_normal:Vec3::ZERO}
            }).collect();
            if reverse {flights.reverse();}
            world.set_flights(flights);
            let mut times=Vec::new();
            for frame in 0..16 {
                renderer.sync(&gpu.device,&gpu.queue,&mut world);
                let mut encoder=gpu.device.create_command_encoder(&Default::default());
                renderer.render(&gpu.device,&gpu.queue,&mut encoder,&target,(256,256),&camera,&scene);
                gpu.queue.submit([encoder.finish()]);
                gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                let time=renderer.read_pass_times(&gpu.device).unwrap().particles;
                if frame>=4 {times.push(time);}
            }
            times.sort_by(f32::total_cmp);
            println!("particle order far_first={reverse}: 256 overlapping grains, Vulkan offscreen 256x256, GPU p50={:.3} ms, p99={:.3} ms",times[6],times[11]);
            images.push(crate::read_texture_rgba8(&gpu,&texture).unwrap());
        }
        assert_eq!(images[0],images[1],"particle ordering changed the visible geometry or lighting");
    }

    #[test]
    #[ignore = "requires native GPU; voxel shell geometry and CPU instance culling"]
    fn coherent_voxel_ball_renders_and_small_distant_voxel_is_not_submitted() {
        let gpu = pollster::block_on(crate::Gpu::new(crate::GraphicsBackend::Vulkan.instance(), None)).unwrap();
        let mut world = vi_world::test_util::small_world(64);
        let material = world.materials().require("regolith").unwrap();
        let center = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 30.0);
        assert!(world.launch_sand_ball(center, material, 100, Vec3::ZERO));
        world.step_debris(1.0 / 30.0);
        let far = (center - Vec3::Z * 1000.0).floor().as_ivec3();
        world.fly(far, far, material, 4);
        let (width, height) = (160, 160);
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sand ball regression"), size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut renderer = VoxelRenderer::new_cached(&gpu.device, &gpu.queue, texture.format(), &world, gpu.pipeline_cache.clone());
        renderer.shadows = ShadowMode::Off;
        renderer.progressive = 1;
        renderer.normals_debug = true;
        let camera = Camera { position: center + Vec3::Z * 25.0, forward: -Vec3::Z, up: Vec3::Y,
            fov_y: 60f32.to_radians() };
        let scene = SceneParams { helmet_visible: false, flashlight: false, sun_dir: Vec3::Y,
            sun_intensity: 1.0, exposure: 1.0, sun_visibility: 0.0, earth_dir: Vec3::Z, earth_radius: 0.02,
            earth_rotation: 0.0, voxel_highlight: None, highlight: None, preview: None, show_flagged_chunks: false,
            time: 0.0, tick_alpha: 0.5 };
        let draw = |renderer: &mut VoxelRenderer, world: &mut VoxelWorld, camera: &Camera| {
            renderer.sync(&gpu.device, &gpu.queue, world);
            renderer.wait_for_active_pipelines(&gpu.device);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (width, height), camera, &scene);
            gpu.queue.submit([encoder.finish()]);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            crate::read_texture_rgba8(&gpu, &texture).unwrap()
        };
        let ball = draw(&mut renderer, &mut world, &camera);
        assert_eq!(renderer.particle_count, 1);
        assert_eq!(renderer.particle_cubes, 0);
        let saved = world.flights().to_vec();
        world.set_flights(Vec::new());
        let empty = draw(&mut renderer, &mut world, &camera);
        let changed = ball.chunks_exact(4).zip(empty.chunks_exact(4)).filter(|(a, b)| a != b).count();
        assert!(changed > 100, "sphere produced no visible geometry: {changed} changed pixels");
        // Head-on view must show only flat +Z normals. A smooth sphere has a gradient.
        let colors: std::collections::HashSet<_> = ball.chunks_exact(4).zip(empty.chunks_exact(4))
            .filter(|(a, b)| a != b).map(|(a, _)| a.to_vec()).collect();
        assert_eq!(colors.len(), 1, "voxel faces must have a single axis-aligned normal");
        let color = colors.iter().next().unwrap();
        assert!(color[2] > 250 && (180..=195).contains(&color[0]) && (180..=195).contains(&color[1]),
            "backface culling must expose the outward +Z normal: {color:?}");
        // Camera-only motion must re-evaluate visibility without a new simulation tick.
        world.set_flights(saved);
        let mut distant = camera;
        distant.position.z += 1000.0;
        draw(&mut renderer, &mut world, &distant);
        assert_eq!(renderer.particle_count, 0);
        draw(&mut renderer, &mut world, &camera);
        assert_eq!(renderer.particle_count, 1);
        if let Ok(path) = std::env::var("VI_SAND_BALL_CAPTURE") {
            renderer.normals_debug = false;
            let offset = Vec3::new(12.0, 9.0, 20.0);
            let angled = Camera { position: center + offset, forward: -offset.normalize(), ..camera };
            let image = draw(&mut renderer, &mut world, &angled);
            std::fs::write(path, &image).unwrap();
        }
    }

    #[test]
    fn visibility_tracks_size_camera_resolution_and_fov() {
        let mut camera = Camera { position: Vec3::new(0.0, 0.0, 1000.0),
            forward: -Vec3::Z, up: Vec3::Y, fov_y: std::f32::consts::FRAC_PI_2 };
        assert!(!particle_visible(&flight(0.0), &camera, 1080, 0.0));
        assert!(particle_visible(&flight(5.0), &camera, 1080, 0.0));
        camera.position.z = 100.0;
        assert!(particle_visible(&flight(0.0), &camera, 1080, 0.0));
        assert!(!particle_visible(&flight(0.0), &camera, 100, 0.0));
        camera.position.z = 1000.0;
        camera.fov_y = 0.2;
        assert!(particle_visible(&flight(0.0), &camera, 1080, 0.0));
        camera.forward = Vec3::Z;
        assert!(!particle_visible(&flight(5.0), &camera, 1080, 0.0));
    }
    #[test]
    fn selection_uses_current_interpolated_position() {
        let mut f = flight(0.0);
        f.from.z = 1000.0;
        f.to.z = 50.0;
        let camera = Camera { position: Vec3::ZERO, forward: Vec3::Z, up: Vec3::Y,
            fov_y: std::f32::consts::FRAC_PI_2 };
        assert!(!particle_visible(&f, &camera, 1080, 0.0));
        assert!(particle_visible(&f, &camera, 1080, 1.0));
    }
}

#[cfg(test)]
#[path = "dag_gpu_tests.rs"]
mod dag_gpu_tests;

#[cfg(test)]
#[path = "voxel_normal_tests.rs"]
mod voxel_normal_tests;

#[cfg(test)]
#[path = "light_gpu_tests.rs"]
mod light_gpu_tests;

#[cfg(test)]
mod xray_tests {
    use super::{world_traced, xray_active, SEEK_AIR_RANGE};
    use glam::Vec3;

    /// CPU model of the shader walk through all-solid 8-voxel chunks: counts DDA steps of a ray
    /// that starts inside rock, until it leaves `world` voxels or passes `range`.
    fn rock_walk_steps(origin: Vec3, dir: Vec3, world: f32, range: f32) -> u32 {
        let dir = dir.normalize();
        let inv = Vec3::ONE / dir;
        let mut chunk = (origin / 8.0).floor();
        let step = dir.signum();
        let next = |c: f32, s: f32| (c + if s > 0.0 { 1.0 } else { 0.0 }) * 8.0;
        let mut steps = 0;
        loop {
            let bound = Vec3::new(next(chunk.x, step.x), next(chunk.y, step.y), next(chunk.z, step.z));
            let t_axis = (bound - origin) * inv;
            let t = t_axis.min_element();
            steps += 1;
            if t > range || (origin + dir * t).min_element() < 0.0 || (origin + dir * t).max_element() >= world {
                return steps;
            }
            let axis = if t_axis.x <= t_axis.y && t_axis.x <= t_axis.z { 0 } else if t_axis.y <= t_axis.z { 1 } else { 2 };
            chunk[axis] += step[axis];
        }
    }

    #[test]
    fn rays_inside_rock_walk_a_bounded_number_of_steps() {
        const WORLD: f32 = 32768.0; // assumed world edge; the ratio grows with it
        let origin = Vec3::splat(WORLD * 0.5) + Vec3::new(0.3, 0.6, 0.1);
        let mut before = 0u64;
        let mut after = 0u64;
        let mut worst = 0;
        for i in 0..512 {
            let a = i as f32 * 2.399_963;
            let z = 1.0 - 2.0 * (i as f32 + 0.5) / 512.0;
            let r = (1.0 - z * z).sqrt();
            let dir = Vec3::new(r * a.cos(), z, r * a.sin());
            before += rock_walk_steps(origin, dir, WORLD, f32::INFINITY) as u64;
            let n = rock_walk_steps(origin, dir, WORLD, SEEK_AIR_RANGE);
            after += n as u64;
            worst = worst.max(n);
        }
        println!("steps per ray in rock: before {:.1}, after {:.1}, worst {worst}", before as f32 / 512.0, after as f32 / 512.0);
        assert!(worst as f32 <= 3.0 * SEEK_AIR_RANGE / 8.0 + 3.0);
        assert!(before >= 20 * after, "expected >= 20x fewer steps: {before} vs {after}");
    }

    #[test]
    fn seek_range_matches_the_shader() {
        let src = include_str!("shaders/common.wgsl");
        assert!(src.contains(&format!("const SEEK_AIR_RANGE: f32 = {SEEK_AIR_RANGE:.1};")));
    }

    #[test]
    fn xray_needs_request_and_solid_camera() {
        assert!(xray_active(true, true));
        assert!(!xray_active(true, false));
        assert!(!xray_active(false, true));
    }

    #[test]
    fn world_is_traced_from_rock_only_with_xray() {
        assert!(world_traced(true, false, false));
        assert!(!world_traced(true, true, false));
        assert!(world_traced(true, true, true));
        assert!(!world_traced(false, true, true));
    }
}
