//! Build-time generated, object-local surface data. This module never bakes at runtime.
use anyhow::{ensure, Result};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

pub const FORMAT_VERSION: u32 = 1;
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
            impostor_pixels: 64.0,
            mesh_pixels: 96.0,
            hysteresis_pixels: 4.0,
        }
    }
}
impl ImpostorLodSettings {
    pub fn validated(self) -> Self {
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
                enabled: self.enabled,
                quality: self.quality,
                geometry: self.geometry,
                ..d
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
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ImpostorView {
    pub direction: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub half_extent: [f32; 2],
    /// Interior rectangle in atlas pixels; padding is outside it.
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
            !asset.mips.is_empty() && (256..=4096).contains(&asset.mips[0].size),
            "invalid impostor resolution"
        );
        for mip in &asset.mips {
            ensure!(
                mip.texels.len() == (mip.size as usize).pow(2),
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
#[cfg(test)]
mod tests {
    use super::*;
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
