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

    /// Compile the exact embedded IR used by Metal, not a toy WGSL shader.
    /// This is a Naga MSL text-emission check, not an Apple driver/pipeline test.
    /// Explicit non-aliasing stage resource mappings let the MSL writer reject
    /// missing bindings instead of emitting placeholder/invalid binding syntax.
    #[test]
    fn embedded_model_shaders_emit_msl() {
        use naga::{AddressSpace, TypeInner, StorageAccess};
        use naga::back::msl::{self, BindTarget, BindSamplerTarget, EntryPointResources};
        use naga::proc::index::{BoundsCheckPolicies, BoundsCheckPolicy};
        for label in ["glTF PBR", "glTF PBR fallback", "model shadow"] {
            let (_, _, bytes, _, _) = ARTIFACTS.iter().find(|entry| entry.1 == label)
                .unwrap_or_else(|| panic!("missing runtime artifact {label}"));
            let module: naga::Module = bincode::deserialize(bytes).unwrap();
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(),
                msl::supported_capabilities()).validate(&module)
                .unwrap_or_else(|e| panic!("{label}: {e:#?}"));
            let mut options = msl::Options {
                lang_version: (2, 4),
                fake_missing_bindings: false,
                bounds_check_policies: BoundsCheckPolicies {
                    index: BoundsCheckPolicy::Restrict,
                    buffer: BoundsCheckPolicy::Restrict,
                    image_load: BoundsCheckPolicy::Restrict,
                    binding_array: BoundsCheckPolicy::Unchecked,
                },
                ..Default::default()
            };
            for (index, entry) in module.entry_points.iter().enumerate() {
                let mut resources = EntryPointResources { sizes_buffer: Some(30), ..Default::default() };
                let (mut buffer, mut texture, mut sampler) = (0, 0, 0);
                for (handle, global) in module.global_variables.iter() {
                    let Some(binding) = global.binding else { continue; };
                    if info.get_entry_point(index)[handle].is_empty() { continue; }
                    let mut target = BindTarget::default();
                    match global.space {
                        AddressSpace::Uniform | AddressSpace::Storage { .. } => {
                            target.buffer = Some(buffer);
                            target.mutable = matches!(global.space, AddressSpace::Storage { access }
                                if access.contains(StorageAccess::STORE));
                            buffer += 1;
                        }
                        AddressSpace::Handle => match module.types[global.ty].inner {
                            TypeInner::Image { .. } => { target.texture = Some(texture); texture += 1; }
                            TypeInner::Sampler { .. } => {
                                target.sampler = Some(BindSamplerTarget::Resource(sampler)); sampler += 1;
                            }
                            ref other => panic!("{label}: unsupported resource {other:?}"),
                        },
                        other => panic!("{label}: unexpected bound address space {other:?}"),
                    }
                    resources.resources.insert(binding, target);
                }
                assert!(buffer <= 30 && sampler <= 16 && texture <= 31, "{label}: stage resource slots exceeded");
                options.per_entry_point_map.insert(entry.name.clone(), resources);
            }
            for entry in &module.entry_points {
                // wgpu-hal specializes the chosen stage before emitting MSL.
                let (specialized, stage_info) = naga::back::pipeline_constants::process_overrides(
                    &module, &info, Some((entry.stage, &entry.name)), &Default::default())
                    .unwrap_or_else(|e| panic!("{label}/{}: {e:#?}", entry.name));
                let (source, translation) = msl::write_string(&specialized, &stage_info, &options,
                    &msl::PipelineOptions {
                        entry_point: Some((entry.stage, entry.name.clone())),
                        vertex_pulling_transform: false, ..Default::default()
                    }).unwrap_or_else(|e| panic!("{label}/{}: MSL write: {e:#?}", entry.name));
                assert!(!source.is_empty(), "{label}/{}", entry.name);
                let stage_index = specialized.entry_points.iter().position(|ep|
                    ep.name == entry.name && ep.stage == entry.stage).expect("specialized entry");
                assert!(translation.entry_point_names[stage_index].is_ok(),
                    "{label}/{}: {:?}", entry.name, translation.entry_point_names[stage_index]);
                if let Some(dir) = std::env::var_os("VI_MSL_CAPTURE_DIR") {
                    let dir = std::path::PathBuf::from(dir);
                    std::fs::create_dir_all(&dir).unwrap();
                    std::fs::write(dir.join(format!("{}_{}.metal", label.replace(' ', "_"), entry.name)), source).unwrap();
                }
            }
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
