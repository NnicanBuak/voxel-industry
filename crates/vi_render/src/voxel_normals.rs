//! Per-voxel normals of natural ground.
//!
//! This is the single owner of the normal options and of how they reach the shaders. Today the
//! normal of an exact surface voxel is derived in WGSL from the occupancy filter
//! (`shaders/voxel_normals.wgsl`); the cache that stores precomputed normals grows here without
//! the renderer or the shading code knowing how a normal is produced.

/// Bit of `frame.dims.y`: 5x5x5 filter instead of 3x3x3.
const FILTER_WIDE_FLAG: u32 = 256;
/// Bit of `frame.dims.y`: trilinear blend of the filtered field.
const INTERPOLATION_FLAG: u32 = 512;
/// Shift of the strength byte in `frame.dims.y`.
const STRENGTH_SHIFT: u32 = 16;

/// What the player asked for, independent of how normals are produced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalSettings {
    /// 0..1: blend between the geometric face normal (0) and the local normal (1).
    pub strength: f32,
    /// Filter radius in voxels: 1 = 3 cubed, 2 = 5 cubed.
    pub filter_radius: u32,
    /// Interpolates the filtered field between voxel centres.
    pub interpolation: bool,
}

impl Default for NormalSettings {
    fn default() -> Self {
        Self { strength: 1.0, filter_radius: 1, interpolation: false }
    }
}

/// Owns the normal options and the data that serves them to the shaders.
#[derive(Debug, Default)]
pub struct VoxelNormalCache {
    settings: NormalSettings,
}

impl VoxelNormalCache {
    pub fn settings(&self) -> NormalSettings {
        self.settings
    }

    pub fn set_settings(&mut self, settings: NormalSettings) {
        self.settings = NormalSettings { strength: settings.strength.clamp(0.0, 1.0), ..settings };
    }

    /// Whether any local normal is shaded; at zero strength the geometric face normal is used.
    pub fn enabled(&self) -> bool {
        self.strength_byte() != 0
    }

    fn strength_byte(&self) -> u32 {
        (self.settings.strength.clamp(0.0, 1.0) * 255.0).round() as u32
    }

    /// Bits of `frame.dims.y` that carry the options; the shaders read them in `voxel_normals.wgsl`.
    pub fn frame_flags(&self) -> u32 {
        (if self.settings.filter_radius >= 2 { FILTER_WIDE_FLAG } else { 0 })
            | (if self.settings.interpolation { INTERPOLATION_FLAG } else { 0 })
            | self.strength_byte() << STRENGTH_SHIFT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_round_trip_the_options() {
        let mut cache = VoxelNormalCache::default();
        assert_eq!(cache.frame_flags(), 255 << 16);
        cache.set_settings(NormalSettings { strength: 0.5, filter_radius: 2, interpolation: true });
        assert_eq!(cache.frame_flags(), 256 | 512 | (128 << 16));
        cache.set_settings(NormalSettings { strength: 0.0, filter_radius: 1, interpolation: false });
        assert_eq!(cache.frame_flags(), 0);
        assert!(!cache.enabled());
    }

    #[test]
    fn strength_is_clamped_and_bits_do_not_overlap_other_flags() {
        let mut cache = VoxelNormalCache::default();
        cache.set_settings(NormalSettings { strength: 7.0, ..NormalSettings::default() });
        assert_eq!(cache.settings().strength, 1.0);
        // Bits used elsewhere in `frame.dims.y`: debug flags below 256, svo/hashdag at 1024/4096,
        // flat shading, structure view from bit 24.
        let flags = VoxelNormalCache::default().frame_flags();
        assert_eq!(flags & (1 | 2 | 32 | 64 | 1024 | 4096 | (15 << 24)), 0);
    }
}
