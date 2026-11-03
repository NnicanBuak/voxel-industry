//! Build-time generated, object-local surface data. This module never bakes at runtime.
use anyhow::{ensure, Result};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

pub const FORMAT_VERSION: u32 = 3;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImpostorQuality {
    Low,
    #[default]
    Medium,
    High,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImpostorGeometry {
    #[default]
    SinglePlane,
    TriPlanar,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModelLodPolicy {
    #[default]
    MeshOnly,
    Auto {
        id: u64,
    },
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ImpostorLodSettings {
    pub enabled: bool,
    pub quality: ImpostorQuality,
    pub geometry: ImpostorGeometry,
    /// Use baked metrics instead of the explicit comparison thresholds below.
    pub automatic: bool,
    /// Experimental: lift the screen-size safety cap before RT reflections are available.
    pub early_transition: bool,
    pub debug_mip: bool,
    /// Negative selects automatic LOD; nonnegative values force a mip for diagnostics.
    pub forced_mip: f32,
    pub policy: ImpostorLodPolicy,
    pub impostor_pixels: f32,
    pub mesh_pixels: f32,
    pub hysteresis_pixels: f32,
}
impl Default for ImpostorLodSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            quality: ImpostorQuality::Medium,
            geometry: ImpostorGeometry::SinglePlane,
            automatic: true,
            early_transition: false,
            debug_mip: false,
            forced_mip: -1.0,
            policy: ImpostorLodPolicy::default(),
            impostor_pixels: 64.0,
            mesh_pixels: 96.0,
            hysteresis_pixels: 4.0,
        }
    }
}
impl ImpostorLodSettings {
    pub fn validated(mut self) -> Self {
        self.policy = self.policy.validated();
        if !self.forced_mip.is_finite() {
            self.forced_mip = -1.0;
        }
        let d = Self::default();
        if !self.impostor_pixels.is_finite()
            || !self.mesh_pixels.is_finite()
            || !self.hysteresis_pixels.is_finite()
            || self.impostor_pixels < 1.0
            || self.mesh_pixels <= self.impostor_pixels
            || self.hysteresis_pixels < 0.0
            || self.hysteresis_pixels * 2.0 >= self.mesh_pixels - self.impostor_pixels
        {
            return Self {
                impostor_pixels: d.impostor_pixels,
                mesh_pixels: d.mesh_pixels,
                hysteresis_pixels: d.hysteresis_pixels,
                ..self
            };
        }
        self
    }
    /// Continuous dead-band: a stationary camera cannot toggle LOD at a threshold.
    pub(crate) fn weight(self, pixels: f32, previous: Option<f32>) -> f32 {
        let s = self.validated();
        if !s.enabled || !pixels.is_finite() {
            return 0.0;
        }
        let raw = ((s.mesh_pixels - pixels) / (s.mesh_pixels - s.impostor_pixels)).clamp(0.0, 1.0);
        let band = s.hysteresis_pixels / (s.mesh_pixels - s.impostor_pixels);
        previous
            .map_or(raw, |p| {
                if raw > p {
                    (raw - band).max(p)
                } else {
                    (raw + band).min(p)
                }
            })
            .clamp(
                if pixels <= s.impostor_pixels - s.hysteresis_pixels {
                    1.0
                } else {
                    0.0
                },
                if pixels >= s.mesh_pixels + s.hysteresis_pixels {
                    0.0
                } else {
                    1.0
                },
            )
    }
}
/// All lengths are object-local GLB units; instance scale cancels in screen ratios.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ImpostorLodPolicy {
    pub target_texels_per_pixel: f32,
    pub max_screen_error_px: f32,
    pub min_impostor_resolution_ratio: f32,
    pub transition_ratio: f32,
    pub bias: f32,
    /// Bounded surface reconstruction budget; zero opts into the legacy fast path.
    pub reconstruction_steps: u32,
}
impl Default for ImpostorLodPolicy {
    fn default() -> Self {
        Self {
            target_texels_per_pixel: 3.0,
            max_screen_error_px: 2.0,
            min_impostor_resolution_ratio: 1.0,
            transition_ratio: 0.25,
            bias: 1.0,
            reconstruction_steps: 128,
        }
    }
}
impl ImpostorLodPolicy {
    pub fn validated(self) -> Self {
        if [
            self.target_texels_per_pixel,
            self.max_screen_error_px,
            self.min_impostor_resolution_ratio,
            self.transition_ratio,
            self.bias,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
            || self.transition_ratio >= 1.0
        {
            Self::default()
        } else {
            self
        }
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ImpostorLodMetrics {
    pub texels_per_unit: f32,
    pub textured_area_fraction: f32,
    /// Worst observed depth / silhouette error on eight extra bake directions,
    /// Low/Medium/High, including validation-grid uncertainty. Not a mathematical bound.
    pub reconstruction_error: [f32; 3],
    pub view_resolution: f32,
}
impl ImpostorLodMetrics {
    fn valid(self) -> bool {
        self.texels_per_unit.is_finite()
            && self.texels_per_unit >= 0.0
            && (0.0..=1.0).contains(&self.textured_area_fraction)
            && self
                .reconstruction_error
                .iter()
                .all(|e| e.is_finite() && *e > 0.0)
            && self.view_resolution.is_finite()
            && self.view_resolution > 0.0
    }
}
impl ImpostorAsset {
    pub(crate) fn lod_weight(
        &self,
        settings: ImpostorLodSettings,
        pixels: f32,
        previous: Option<f32>,
    ) -> f32 {
        let mut s = settings.validated();
        if s.automatic {
            let p = self.policy.unwrap_or(s.policy).validated();
            let diameter = (self.bounds_max - self.bounds_min).length();
            // Untextured materials impose no texture constraint: geometry still limits LOD.
            let texture = if self.metrics.texels_per_unit > 0.0 {
                self.metrics.texels_per_unit * diameter / p.target_texels_per_pixel
            } else {
                f32::INFINITY
            };
            let quality = match s.quality {
                ImpostorQuality::Low => 0,
                ImpostorQuality::Medium => 1,
                ImpostorQuality::High => 2,
            };
            let geometry =
                p.max_screen_error_px * diameter / self.metrics.reconstruction_error[quality];
            let resolution = self.metrics.view_resolution / p.min_impostor_resolution_ratio;
            let limit = texture.min(geometry).min(resolution);
            // Asset bias is an explicit quality override: >1 switches later, <1 earlier.
            s.mesh_pixels = limit / p.bias;
            if !s.early_transition {
                s.mesh_pixels = s.mesh_pixels.min(96.0);
            }
            s.impostor_pixels = s.mesh_pixels * (1.0 - p.transition_ratio);
            s.hysteresis_pixels = (s.mesh_pixels - s.impostor_pixels) * 0.1;
            // Do not fall back to fixed thresholds for a tiny quality limit.
            if s.impostor_pixels < 1.0 {
                return 0.0;
            }
        }
        // Quality limits are hard upper endpoints, including after a camera teleport.
        if s.automatic && pixels >= s.mesh_pixels {
            return 0.0;
        }
        s.weight(pixels, previous)
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ImpostorView {
    pub direction: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub half_extent: [f32; 2],
    /// Bake scratch rectangle; serialized assets use the entire independent view layer.
    pub rect: [u32; 4],
}
/// Linear channels: base/coverage, signed normal/depth, roughness/metallic/AO/unlit, emission.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, Serialize, Deserialize, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct ImpostorTexel {
    pub base: [f32; 4],
    pub normal_depth: [f32; 4],
    pub material: [f32; 4],
    pub emission: [f32; 4],
}
#[derive(Debug, Serialize, Deserialize)]
pub struct ImpostorMip {
    pub size: u32,
    pub texels: Vec<ImpostorTexel>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct ImpostorAsset {
    pub version: u32,
    pub source_hash: [u8; 32],
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub views: [ImpostorView; 6],
    /// Area-weighted source density and measured reconstruction error in GLB units.
    pub metrics: ImpostorLodMetrics,
    /// Optional asset-specific policy, written by the bake manifest.
    pub policy: Option<ImpostorLodPolicy>,
    /// Six independent square layers per mip, view-major (no atlas gutters).
    pub mips: Vec<ImpostorMip>,
}
impl ImpostorAsset {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        use bincode::Options;
        let raw = zstd::stream::decode_all(bytes)?;
        let asset: Self = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(2 * 1024 * 1024 * 1024)
            .deserialize(&raw)?;
        ensure!(
            asset.version == FORMAT_VERSION,
            "unsupported impostor format"
        );
        ensure!(
            asset.bounds_min.is_finite()
                && asset.bounds_max.is_finite()
                && asset.bounds_min.cmple(asset.bounds_max).all(),
            "invalid impostor bounds"
        );
        ensure!(
            !asset.mips.is_empty()
                && (128..=2048).contains(&asset.mips[0].size)
                && asset.mips[0].size.is_power_of_two(),
            "invalid impostor resolution"
        );
        ensure!(asset.metrics.valid(), "invalid impostor LOD metrics");
        if let Some(policy) = asset.policy {
            ensure!(policy == policy.validated(), "invalid asset LOD policy");
        }
        for v in &asset.views {
            ensure!(
                v.direction.is_finite()
                    && v.right.is_finite()
                    && v.up.is_finite()
                    && v.half_extent.iter().all(|e| e.is_finite() && *e > 0.0)
                    && v.rect == [0, 0, asset.mips[0].size, asset.mips[0].size],
                "invalid impostor view"
            );
        }
        ensure!(
            asset.mips.len() == asset.mips[0].size.ilog2() as usize + 1,
            "incomplete impostor mip chain"
        );
        for (level, mip) in asset.mips.iter().enumerate() {
            ensure!(
                mip.size == asset.mips[0].size >> level
                    && mip.texels.len() == (mip.size as usize).pow(2) * 6,
                "invalid impostor mip"
            );
        }
        Ok(asset)
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        Ok(zstd::stream::encode_all(
            bincode::serialize(self)?.as_slice(),
            3,
        )?)
    }
    pub fn byte_size(&self) -> u64 {
        self.mips.iter().map(|m| m.texels.len() as u64 * 64).sum()
    }
}
pub(crate) fn projected_pixels(
    min: Vec3,
    max: Vec3,
    transform: Mat4,
    camera: &crate::Camera,
    size: (u32, u32),
) -> f32 {
    let center = transform.transform_point3((min + max) * 0.5);
    let half = (max - min) * 0.5;
    let radius = (transform.x_axis.truncate().abs() * half.x
        + transform.y_axis.truncate().abs() * half.y
        + transform.z_axis.truncate().abs() * half.z)
        .length();
    let z = (center - camera.position).dot(camera.forward.normalize_or(Vec3::Z));
    if z <= radius + 0.05 {
        return f32::INFINITY;
    }
    radius * size.1 as f32 / ((camera.fov_y * 0.5).tan() * (z - radius))
}
/// Bounds the largest stretch, including shear. The induced 1/inf norm bound is
/// exact for axis-aligned scale and conservative for rotated instances.
pub(crate) fn quality_pixels(pixels: f32, min: Vec3, max: Vec3, transform: Mat4) -> f32 {
    let x = transform.x_axis.truncate().abs();
    let y = transform.y_axis.truncate().abs();
    let z = transform.z_axis.truncate().abs();
    let norm1 = x.element_sum().max(y.element_sum()).max(z.element_sum());
    let norm_inf = (x + y + z).max_element();
    let stretch = (norm1 * norm_inf)
        .sqrt()
        .min((x.length_squared() + y.length_squared() + z.length_squared()).sqrt());
    let half = (max - min) * 0.5;
    let world_diameter = (x * half.x + y * half.y + z * half.z).length() * 2.0;
    pixels * ((max - min).length() * stretch / world_diameter.max(1e-12)).max(1.0)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn metric_asset() -> ImpostorAsset {
        ImpostorAsset {
            version: FORMAT_VERSION,
            source_hash: [0; 32],
            bounds_min: Vec3::ZERO,
            bounds_max: Vec3::new(3.0, 4.0, 0.0),
            views: [ImpostorView {
                direction: Vec3::Z,
                right: Vec3::X,
                up: Vec3::Y,
                half_extent: [1.5, 2.0],
                rect: [0, 0, 512, 512],
            }; 6],
            metrics: ImpostorLodMetrics {
                texels_per_unit: 300.0,
                textured_area_fraction: 1.0,
                reconstruction_error: [0.02; 3],
                view_resolution: 512.0,
            },
            policy: None,
            mips: Vec::new(),
        }
    }
    #[test]
    fn auto_requires_texture_geometry_and_resolution_together() {
        let mut a = metric_asset();
        let s = ImpostorLodSettings {
            early_transition: true,
            ..Default::default()
        };
        assert_eq!(a.lod_weight(s, 510.0, None), 0.0); // texture limit = 500px
        assert_eq!(a.lod_weight(s, 300.0, None), 1.0);
        a.metrics.texels_per_unit = 30.0; // same bounds, lower source resolution
        assert_eq!(a.lod_weight(s, 60.0, None), 0.0);
        a.metrics.texels_per_unit = 0.0; // untextured uses geometry + resolution
        a.metrics.reconstruction_error = [0.5; 3]; // geometry limit = 20px
        assert_eq!(a.lod_weight(s, 21.0, Some(1.0)), 0.0);
        a.metrics.reconstruction_error = [0.02; 3];
        a.metrics.view_resolution = 100.0;
        assert_eq!(a.lod_weight(s, 101.0, None), 0.0);
        assert_eq!(a.lod_weight(s, 70.0, None), 1.0);
        a.policy = Some(ImpostorLodPolicy {
            bias: 2.0,
            ..Default::default()
        });
        assert_eq!(a.lod_weight(s, 70.0, None), 0.0);
    }
    #[test]
    fn early_auto_is_opt_in_and_nonuniform_scale_is_conservative() {
        let a = metric_asset();
        assert_eq!(a.lod_weight(Default::default(), 100.0, None), 0.0);
        let uniform = Mat4::from_scale(Vec3::splat(10.0));
        assert!((quality_pixels(100.0, a.bounds_min, a.bounds_max, uniform) - 100.0).abs() < 1e-4);
        let stretched = Mat4::from_scale(Vec3::new(1.0, 1.0, 20.0));
        assert!(quality_pixels(100.0, a.bounds_min, a.bounds_max, stretched) >= 2000.0);
    }
    #[test]
    fn invalid_policy_never_reaches_gpu() {
        let p = ImpostorLodPolicy {
            bias: f32::NAN,
            ..Default::default()
        };
        assert_eq!(p.validated(), ImpostorLodPolicy::default());
        let s = ImpostorLodSettings {
            forced_mip: f32::NAN,
            policy: p,
            ..Default::default()
        }
        .validated();
        assert_eq!(s.forced_mip, -1.0);
        assert_eq!(s.policy, ImpostorLodPolicy::default());
    }
    #[test]
    fn lod_endpoints_and_deadband() {
        let s = ImpostorLodSettings::default();
        assert_eq!(s.weight(40.0, Some(0.0)), 1.0);
        assert_eq!(s.weight(120.0, Some(1.0)), 0.0);
        let w = s.weight(80.0, None);
        assert_eq!(s.weight(81.0, Some(w)), w);
        assert_eq!(s.weight(79.0, Some(w)), w);
    }
    #[test]
    fn screen_size_tracks_internal_resolution_and_near_plane() {
        let camera = crate::Camera {
            position: Vec3::new(0.0, 0.0, 20.0),
            forward: -Vec3::Z,
            up: Vec3::Y,
            fov_y: 1.0,
        };
        let a = projected_pixels(-Vec3::ONE, Vec3::ONE, Mat4::IDENTITY, &camera, (1920, 1080));
        let b = projected_pixels(-Vec3::ONE, Vec3::ONE, Mat4::IDENTITY, &camera, (960, 540));
        assert!((a - b * 2.0).abs() < 1e-4);
        assert!(projected_pixels(
            -Vec3::ONE,
            Vec3::ONE,
            Mat4::from_translation(camera.position),
            &camera,
            (960, 540)
        )
        .is_infinite());
    }
}
