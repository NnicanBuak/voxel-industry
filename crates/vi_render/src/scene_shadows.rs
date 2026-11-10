//! Experimental sun depth map of the actual posed model triangles, not collision hulls.
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

pub(crate) const DEFAULT_MAP_SIZE: u32 = 2048;
pub(crate) const MIN_MAP_SIZE: u32 = 1024;
pub(crate) const MAX_MAP_SIZE: u32 = 8192;
// Receiver offset toward the sun (voxels) that hides acne when lookups snap to voxel centres.
const PIXELATED_BIAS: f32 = 1.8;
/// Widest depth-map texel (voxels): every quality level resolves finer than the voxel grid that
/// Pixelated shadows follow. The map covers `size · MAX_TEXEL_VOXELS` voxels across, not the whole
/// object draw radius (192 m at High made 4096 texels about one voxel each).
const MAX_TEXEL_VOXELS: f32 = 0.5;
/// Maps this small (Low quality) or voxel-snapped ones (Pixelated) ignore occluders closer than
/// this to a model or building receiver (voxels): an object never shadows itself there.
const OBJECT_SELF_MARGIN: f32 = 3.0;
const LOW_MAP_SIZE: u32 = 1024;

/// Half-width of the depth map (voxels): the object draw radius, limited so a texel stays at most
/// [`MAX_TEXEL_VOXELS`] wide at map side `size`.
pub(crate) fn map_reach(size: u32, draw_radius: f32) -> f32 {
    draw_radius.min(size.clamp(MIN_MAP_SIZE, MAX_MAP_SIZE) as f32 * MAX_TEXEL_VOXELS * 0.5)
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct ShadowUniform {
    matrix: [[f32; 4]; 4],
    origin: [f32; 4],
    // depth map enabled, map width, depth bias, lookups snap to voxel cells (Pixelated)
    params: [f32; 4],
}

fn projection(camera: Vec3, sun: Vec3, reach: f32, enabled: bool, pixelated: bool, size: u32) -> ShadowUniform {
    let sun = sun.normalize_or(Vec3::Y);
    let up = if sun.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };
    let reach = reach.max(16.0);
    let rotation = Mat4::look_at_rh(Vec3::ZERO, -sun, up);
    let texel = 2.0 * reach / size as f32;
    let center = rotation.transform_point3(camera);
    let snapped = Vec3::new((center.x / texel).round() * texel,
        (center.y / texel).round() * texel, center.z);
    let origin = rotation.inverse().transform_point3(snapped);
    let view = Mat4::look_at_rh(sun * reach, Vec3::ZERO, up);
    let matrix = Mat4::orthographic_rh(-reach, reach, -reach, reach, 0.0, 2.0 * reach) * view;
    // w: self-shadow margin of model and building receivers, in depth-map units.
    let margin = if pixelated || size <= LOW_MAP_SIZE { OBJECT_SELF_MARGIN / (2.0 * reach) } else { 0.0 };
    ShadowUniform {
        matrix: matrix.to_cols_array_2d(),
        origin: origin.extend(margin).to_array(),
        params: [enabled as u8 as f32, size as f32,
            if pixelated { PIXELATED_BIAS } else { 0.05 } / (2.0 * reach), pixelated as u8 as f32],
    }
}

pub(crate) struct SceneShadows {
    pub view: wgpu::TextureView,
    pub uniform: wgpu::Buffer,
    pub layout: wgpu::BindGroupLayout,
    pub group: wgpu::BindGroup,
    previous: Option<(ShadowUniform, u64)>,
    size: u32,
    /// Bumped when the depth texture is recreated; bind groups holding `view` must be rebuilt.
    pub generation: u64,
}

impl SceneShadows {
    fn depth_view(device: &wgpu::Device, size: u32) -> wgpu::TextureView {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("model triangle sun depth"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        }).create_view(&Default::default())
    }

    /// Recreates the depth map at `size` texels per side (clamped); the next `prepare` redraws it.
    pub fn resize(&mut self, device: &wgpu::Device, size: u32) {
        let size = size.clamp(MIN_MAP_SIZE, MAX_MAP_SIZE);
        if size == self.size { return; }
        self.size = size;
        self.view = Self::depth_view(device, size);
        self.previous = None;
        self.generation += 1;
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let view = Self::depth_view(device, DEFAULT_MAP_SIZE);
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("model triangle sun projection"), size: std::mem::size_of::<ShadowUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model shadow projection"), entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0, visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false, min_binding_size: None }, count: None,
            }],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("model shadow projection"), layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }],
        });
        Self { view, uniform, layout, group, previous: None, size: DEFAULT_MAP_SIZE, generation: 0 }
    }

    /// Reach (half-width, voxels) of this map for an object draw radius, see [`map_reach`].
    pub fn reach(&self, draw_radius: f32) -> f32 { map_reach(self.size, draw_radius) }

    pub fn bytes(&self) -> u64 { (self.size as u64).pow(2) * 4 + std::mem::size_of::<ShadowUniform>() as u64 }

    pub fn prepare(&mut self, queue: &wgpu::Queue, camera: Vec3, sun: Vec3, reach: f32, enabled: bool, pixelated: bool, revision: u64) -> bool {
        let uniform = projection(camera, sun, reach, enabled, pixelated, self.size);
        let changed = self.previous != Some((uniform, revision));
        if self.previous.is_none_or(|(old, _)| old != uniform) {
            queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
            crate::renderer::note_upload(std::mem::size_of::<ShadowUniform>());
        }
        self.previous = Some((uniform, revision));
        changed && enabled
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, models: Option<&crate::model_gpu::ModelRenderer>,
        camera: Vec3, reach: f32, timer: Option<wgpu::RenderPassTimestampWrites<'_>>, exclude_player: bool) -> u32 {
        // Clear every redraw, including empty scenes: removed/moved models leave no stale shadows.
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            multiview_mask: None,
            label: Some("model triangle sun shadows"), color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }), timestamp_writes: timer, occlusion_query_set: None,
        });
        pass.set_bind_group(0, &self.group, &[]);
        models.map_or(0, |models| models.draw_shadows(&mut pass, camera, reach, exclude_player))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_quality_resolves_finer_than_the_voxel_and_keeps_short_radii() {
        for size in [1024, 2048, 4096, 8192] {
            let reach = map_reach(size, 1920.0);
            assert!(2.0 * reach / size as f32 <= MAX_TEXEL_VOXELS + 1e-6, "{size}: texel {}", 2.0 * reach / size as f32);
        }
        assert_eq!(map_reach(4096, 80.0), 80.0, "short draw radii stay as they are");
        assert!(map_reach(4096, 1920.0) > map_reach(1024, 1920.0), "higher quality reaches further");
    }

    #[test]
    fn self_shadow_margin_only_for_pixelated_or_low_maps() {
        let at = |pixelated, size| projection(Vec3::ZERO, Vec3::Y, 400.0, true, pixelated, size).origin[3];
        assert_eq!(at(false, 2048), 0.0);
        assert_eq!(at(false, 4096), 0.0);
        assert!(at(false, 1024) > 0.0);
        assert!(at(true, 4096) > 0.0);
        assert!((at(true, 4096) * 800.0 - OBJECT_SELF_MARGIN).abs() < 1e-4);
    }

    #[test]
    fn sun_projection_uses_near_to_far_depth_and_preserves_vertical_sun() {
        for sun in [Vec3::X, Vec3::Y, -Vec3::Y, Vec3::new(0.2, 0.8, 0.5)] {
            let camera = Vec3::new(10500.0, -6100.0, 23400.0);
            let uniform = projection(camera, sun, 640.0, true, false, DEFAULT_MAP_SIZE);
            let matrix = Mat4::from_cols_array_2d(&uniform.matrix);
            let origin = Vec3::from_slice(&uniform.origin);
            let center = matrix.transform_point3(camera - origin);
            let nearer = matrix.transform_point3(camera - origin + sun.normalize() * 100.0);
            assert!(matrix.is_finite() && center.is_finite());
            assert!(center.x.abs() <= 1.0 / DEFAULT_MAP_SIZE as f32 + 1e-4);
            assert!(center.y.abs() <= 1.0 / DEFAULT_MAP_SIZE as f32 + 1e-4);
            assert!((center.z - 0.5).abs() < 1e-4);
            assert!(nearer.z < center.z);
        }
    }
}
