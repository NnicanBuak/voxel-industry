//! Experimental sun depth map of the actual posed model triangles, not collision hulls.
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
#[cfg(test)]
use glam::Mat4;

/// Side of the sun depth map, texels. One size for every mode: the shadow reads it on the voxel grid
/// (Hard) or a half-voxel grid (Smooth), so more texels than that would not show.
pub(crate) const MAP_SIZE: u32 = 4096;
// Receiver offset toward the sun (voxels) that hides acne when lookups snap to grid-cell centres.
const GRID_BIAS: f32 = 1.8;
/// Half-width of the depth map at most (voxels); 4096 texels over 1024 voxels give a quarter voxel.
const MAX_REACH_VOXELS: f32 = 512.0;
/// Occluders closer than this in front of a model or building receiver (voxels) are ignored: an
/// object never shadows itself through the voxel-grid lookup.
const OBJECT_SELF_MARGIN: f32 = 3.0;

/// Half-width of the depth map (voxels): the object draw radius, limited to [`MAX_REACH_VOXELS`].
pub(crate) fn map_reach(_size: u32, draw_radius: f32) -> f32 {
    draw_radius.min(MAX_REACH_VOXELS)
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Pod, Zeroable)]
pub(crate) struct ShadowUniform {
    matrix: [[f32; 4]; 4],
    origin: [f32; 4],
    // depth map enabled, map width, depth bias, reserved
    params: [f32; 4],
}

fn projection(camera: Vec3, sun: Vec3, reach: f32, enabled: bool, size: u32) -> ShadowUniform {
    let sun = sun.normalize_or(Vec3::Y);
    let up = if sun.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };
    let reach = reach.max(16.0);
    let rotation = glam::camera::rh::view::look_at_mat4(Vec3::ZERO, -sun, up);
    let texel = 2.0 * reach / size as f32;
    let center = rotation.transform_point3(camera);
    let snapped = Vec3::new((center.x / texel).round() * texel,
        (center.y / texel).round() * texel, center.z);
    let origin = rotation.inverse().transform_point3(snapped);
    let view = glam::camera::rh::view::look_at_mat4(sun * reach, Vec3::ZERO, up);
    let matrix = glam::camera::rh::proj::directx::orthographic(-reach, reach, -reach, reach, 0.0, 2.0 * reach) * view;
    // w: self-shadow margin of model and building receivers, in depth-map units.
    let margin = OBJECT_SELF_MARGIN / (2.0 * reach);
    ShadowUniform {
        matrix: matrix.to_cols_array_2d(),
        origin: origin.extend(margin).to_array(),
        params: [enabled as u8 as f32, size as f32,
            GRID_BIAS / (2.0 * reach), 0.0],
    }
}

pub(crate) struct SceneShadows {
    pub view: wgpu::TextureView,
    pub uniform: wgpu::Buffer,
    pub layout: wgpu::BindGroupLayout,
    pub group: wgpu::BindGroup,
    previous: Option<(ShadowUniform, u64)>,
    size: u32,
    /// Bumped when the depth texture is recreated (never now); bind groups holding `view` rebuild on change.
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

    pub fn new(device: &wgpu::Device) -> Self {
        let view = Self::depth_view(device, MAP_SIZE);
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
        Self { view, uniform, layout, group, previous: None, size: MAP_SIZE, generation: 0 }
    }

    /// Reach (half-width, voxels) of this map for an object draw radius, see [`map_reach`].
    pub fn reach(&self, draw_radius: f32) -> f32 { map_reach(self.size, draw_radius) }

    pub fn bytes(&self) -> u64 { (self.size as u64).pow(2) * 4 + std::mem::size_of::<ShadowUniform>() as u64 }

    pub fn prepare(&mut self, queue: &wgpu::Queue, camera: Vec3, sun: Vec3, reach: f32, enabled: bool, revision: u64) -> bool {
        let uniform = projection(camera, sun, reach, enabled, self.size);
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
    fn texel_is_a_quarter_voxel_at_full_reach_and_short_radii_stay() {
        assert_eq!(2.0 * map_reach(MAP_SIZE, 1920.0) / MAP_SIZE as f32, 0.25);
        assert_eq!(map_reach(MAP_SIZE, 80.0), 80.0);
    }

    #[test]
    fn self_shadow_margin_and_bias_are_the_voxel_grid_values_in_every_mode() {
        let uniform = projection(Vec3::ZERO, Vec3::Y, 400.0, true, MAP_SIZE);
        assert!((uniform.origin[3] * 800.0 - OBJECT_SELF_MARGIN).abs() < 1e-4);
        assert!((uniform.params[2] * 800.0 - GRID_BIAS).abs() < 1e-4);
    }

    #[test]
    fn sun_projection_uses_near_to_far_depth_and_preserves_vertical_sun() {
        for sun in [Vec3::X, Vec3::Y, -Vec3::Y, Vec3::new(0.2, 0.8, 0.5)] {
            let camera = Vec3::new(10500.0, -6100.0, 23400.0);
            let uniform = projection(camera, sun, 640.0, true, MAP_SIZE);
            let matrix = Mat4::from_cols_array_2d(&uniform.matrix);
            let origin = Vec3::from_slice(&uniform.origin);
            let center = matrix.transform_point3(camera - origin);
            let nearer = matrix.transform_point3(camera - origin + sun.normalize() * 100.0);
            assert!(matrix.is_finite() && center.is_finite());
            assert!(center.x.abs() <= 1.0 / MAP_SIZE as f32 + 1e-4);
            assert!(center.y.abs() <= 1.0 / MAP_SIZE as f32 + 1e-4);
            assert!((center.z - 0.5).abs() < 1e-4);
            assert!(nearer.z < center.z);
        }
    }
}
