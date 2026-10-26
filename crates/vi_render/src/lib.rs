//! GPU-driven voxel surfaces with one opaque indirect draw.

mod gpu;
mod clipmaps;
mod renderer;
mod voxel_buffers;
mod meshing;
mod surface;

pub use gpu::{read_texture_rgba8, Gpu, GraphicsBackend};
pub use renderer::{Camera, ObjectInstance, PassTimes, PreviewBox, Projection, SceneParams, VoxelRenderer, MIN_RENDER_SCALE, SUN_ANGULAR_RADIUS};
pub use voxel_buffers::UploadStats;
pub use surface::SurfaceStats;
pub use wgpu;
