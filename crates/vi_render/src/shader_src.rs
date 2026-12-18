//! Immutable shader sources and build-time artifacts shared by every pipeline.

/// `common.wgsl` plus the modules it depends on and that depend on it (WGSL module scope is
/// order-independent). Every pipeline that included `common.wgsl` includes this instead.
pub(crate) const COMMON: &str = concat!(
    include_str!("shaders/common.wgsl"),
    "\n",
    include_str!("shaders/voxel_normal_cache.wgsl"),
    "\n",
    include_str!("shaders/voxel_normals.wgsl"),
    "\n",
    include_str!("shaders/material_detail.wgsl"),
);

/// (SHA-256 of exact shaken source, label, serialized validated Naga module, optional SPIR-V, default-only).
type Artifact = (&'static str, &'static str, &'static [u8], Option<&'static [u8]>, bool);
const ARTIFACTS: &[Artifact] = include!(concat!(env!("OUT_DIR"), "/shader_artifacts.rs"));

/// WGSL module source with unreachable top-level declarations removed (see `shader_shake`).
pub(crate) fn wgsl(source: &str) -> wgpu::ShaderSource<'static> {
    compiled_source(crate::shader_shake::shake(source), false)
}

/// Construct a pipeline module for only the named stages. Reduces both the driver's reachable
/// shader code and the number of unrelated changes that can invalidate its cache.
pub(crate) fn wgsl_selected(source: &str, entries: &[&str]) -> wgpu::ShaderSource<'static> {
    compiled_source(crate::shader_shake::shake_selected(source, entries), false)
}

/// Use only where every pipeline stage uses default compilation constants. The registry may
/// provide a safe SPIR-V artifact with those exact defaults resolved ahead of time.
pub(crate) fn wgsl_selected_defaults(source: &str, entries: &[&str]) -> wgpu::ShaderSource<'static> {
    compiled_source(crate::shader_shake::shake_selected(source, entries), true)
}

fn compiled_source(source: String, defaults: bool) -> wgpu::ShaderSource<'static> {
    use sha2::{Digest, Sha256};
    let preference = std::env::var("VI_SHADER_SOURCE").ok();
    // An explicit baseline for performance comparisons and troubleshooting. No unsafe ingestion.
    if preference.as_deref() == Some("wgsl") {
        return wgpu::ShaderSource::Wgsl(source.into());
    }
    let key = format!("{:x}", Sha256::digest(source.as_bytes()));
    let artifact = ARTIFACTS.binary_search_by(|entry| entry.0.cmp(key.as_str()))
        .ok().map(|index| &ARTIFACTS[index]);
    if let Some((_, label, ir, spirv, default_only)) = artifact {
        // Wgpu's safe SPIR-V input reparses/validates the artifact, and may emit it again for
        // the Vulkan driver. For modules carrying non-default pipeline overrides, retain pre-parsed IR so
        // every normal wgpu specialization, bounds check and backend capability check still applies.
        // Metal always receives IR. Pipeline binaries are never universal between drivers.
        if cfg!(any(target_os = "windows", target_os = "linux")) && preference.as_deref() != Some("naga")
            && (!*default_only || defaults) {
            if let Some(bytes) = spirv {
                log::info!("shader source {label}: embedded SPIR-V (wgpu validated)");
                let words = bytes.chunks_exact(4).map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
                    .collect::<Vec<_>>();
                return wgpu::ShaderSource::SpirV(words.into());
            }
        }
        match bincode::deserialize::<naga::Module>(ir) {
            Ok(module) => {
                log::info!("shader source {label}: embedded pre-parsed Naga IR");
                return wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(module));
            }
            Err(error) => log::error!("shader source {label}: invalid embedded IR: {error}; using WGSL"),
        }
    } else {
        log::warn!("shader source {key}: no matching build-time artifact, using WGSL");
    }
    wgpu::ShaderSource::Wgsl(source.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dda_runtime_sources_match_embedded_spirv() {
        use sha2::{Digest, Sha256};
        let inv = vi_core::units::BUILDING_BLOCK_VOXELS.recip();
        let trace = crate::rt::frame::dda_trace_source(inv);
        let light = crate::rt::frame::dda_light_source(inv);
        for (source, entries) in [
            (&trace, &["dda_primary"][..]),
            (&trace, &["dda_sun"][..]),
            (&trace, &["dda_reflect"][..]),
            (&light, &["vs_fullscreen", "fs_world_dda"][..]),
        ] {
            let shaken = crate::shader_shake::shake_selected(source, entries);
            let key = format!("{:x}", Sha256::digest(shaken.as_bytes()));
            let index = ARTIFACTS.binary_search_by(|entry| entry.0.cmp(key.as_str()))
                .expect("runtime DDA source must match a build-time artifact");
            assert!(ARTIFACTS[index].3.is_some(), "{entries:?} must have validated SPIR-V");
        }
    }

    #[test]
    fn embedded_shader_artifacts_are_ordered_and_decode() {
        assert!(!ARTIFACTS.is_empty());
        assert!(ARTIFACTS.windows(2).all(|pair| pair[0].0 < pair[1].0));
        for (_, label, bytes, spirv, default_only) in ARTIFACTS {
            let module: naga::Module = bincode::deserialize(bytes).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert!(!module.entry_points.is_empty(), "{label}");
            if let Some(bytes) = spirv {
                assert_eq!(bytes.len() % 4, 0, "{label}");
                assert_eq!(&bytes[..4], &0x0723_0203u32.to_le_bytes(), "{label}");
                assert!(module.overrides.is_empty() || *default_only, "{label}: specialization must be preserved");
            }
        }
    }
}
