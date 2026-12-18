#[path = "src/shader_shake.rs"]
mod shader_shake;
#[allow(dead_code)]
#[path = "../vi_core/src/units.rs"]
mod units;

// Shader validation is part of building: no GPU, window or test execution is needed.
fn main() {
    fn collect(dir: &std::path::Path, files: &mut Vec<std::path::PathBuf>) {
        println!("cargo:rerun-if-changed={}", dir.display());
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() { collect(&path, files); }
            else if path.extension().is_some_and(|ext| ext == "wgsl") { files.push(path); }
            else if path.extension().is_some_and(|ext| ext == "rs")
                && !path.file_name().unwrap().to_string_lossy().contains("test") {
                println!("cargo:rerun-if-changed={}", path.display());
                let source = std::fs::read_to_string(&path).unwrap();
                if source.contains("create_render_pipeline") || source.contains("create_compute_pipeline")
                    || source.contains("include_str!(") || path.ends_with("shader_shake.rs") {
                    files.push(path);
                }
            }
        }
    }
    println!("cargo:rerun-if-changed=../vi_core/src/units.rs");
    let mut files = Vec::new();
    collect(std::path::Path::new("src"), &mut files);
    files.sort();
    let manifest = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    use sha2::{Digest, Sha256};
    let entries = files.iter().map(|path| {
        println!("cargo:rerun-if-changed={}", path.display());
        let hash = format!("{:x}", Sha256::digest(std::fs::read(manifest.join(path)).unwrap()));
        format!("({:?}, {:?}),\n", path.to_string_lossy().replace('\\', "/"), hash)
    }).collect::<String>();
    std::fs::write(std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("shader_sources.rs"), format!("&[\n{entries}]\n")).unwrap();
    let read = |name: &str| {
        let path = format!("src/shaders/{name}.wgsl");
        println!("cargo:rerun-if-changed={path}");
        std::fs::read_to_string(path).unwrap()
    };
    let common = format!("{}\n{}\n{}\n{}", read("common"), read("voxel_normal_cache"), read("voxel_normals"), read("material_detail"));
    let rt_common = common.replace("// HW_RESIDENT_BODY", &read("rt_resident"));
    let world = read("world");
    let gbuffer = read("rt_gbuffer");
    // Match the exact runtime assembler. This must change when core units change.
    let building_grid_inv = units::BUILDING_BLOCK_VOXELS.recip();
    let prefix = format!("const BUILDING_GRID_INV: f32 = {building_grid_inv:?};");
    let scene = format!("{prefix}\n{common}");
    let world_scene = format!("{scene}\n{world}");
    let cached = format!("{world_scene}\n{}", read("cached"));
    let rt = format!("{world_scene}\n{gbuffer}");
    let rt_trace = format!("enable wgpu_ray_query;\n{prefix}\n{rt_common}\n{world}\n{gbuffer}\n{}", read("rt_trace"));
    let mut sources: Vec<(String, String, Vec<&str>)> = vec![
        ("voxel normal pages".into(), format!("const BUILDING_GRID_INV: f32 = 0.2;\n{}\n{}", common.replace("var<storage, read> voxel_normal_data:", "var<storage, read_write> voxel_normal_data:"), read("voxel_normal_update")), vec![]),
        ("world".into(), world_scene.clone(), vec![]),
        ("world sky".into(), world_scene.clone(), vec!["vs_fullscreen", "fs_sky"]),
        ("world fast".into(), world_scene.clone(), vec!["vs_fullscreen", "fs_world_fast"]),
        ("world full".into(), world_scene.clone(), vec!["vs_fullscreen", "fs_world"]),
        ("world bootstrap".into(), world_scene.clone(), vec!["vs_fullscreen", "fs_sky", "fs_world_fast"]),
        ("RT trace".into(), rt_trace.clone(), vec![]),
        ("RT GI".into(), format!("{rt_trace}\n{}", read("rt_gi")), vec![]),
        ("RT light".into(), format!("{rt}\n{}", read("rt_light")), vec![]),
        ("vortex".into(), read("vortex"), vec![]),
        ("taa".into(), read("taa"), vec![]),
        ("bloom".into(), read("bloom"), vec![]),
        ("startup preview".into(), read("startup_preview"), vec![]),
        ("RT probe".into(), std::fs::read_to_string("src/rt/probe.wgsl").unwrap(), vec![]),
        ("model shadow".into(), format!("{}\n{}", read("model_build"), read("model_shadow")), vec![]),
        ("voxel particles and smoke".into(), format!("{scene}\n{}", read("particles")), vec![]),
        ("glTF PBR".into(), format!("{scene}\n{}\n{}\n{}\n{}", read("model_build"), read("model_reflection"), read("model_lighting"), read("model")), vec![]),
        ("glTF PBR fallback".into(), format!("{scene}\n{}\n{}\n{}\n{}", read("model_build"), shader_shake::MODEL_REFLECTION_FALLBACK, read("model_lighting"), read("model")), vec![]),
        ("cached".into(), cached.clone(), vec![]),
        ("GI".into(), format!("{cached}\n{}", read("cached_gi")), vec![]),
        ("HVIC".into(), format!("{cached}\n{}", read("hvic")), vec![]),
        ("clipmaps".into(), format!("{common}\n{}", read("clipmaps")), vec![]),
        ("objects and rock fragments".into(), format!("{scene}\n{}", read("objects")), vec![]),
        ("composite".into(), format!("{scene}\n{}", read("composite")), vec![]),
        ("history seed".into(), format!("{scene}\n{}", read("history_seed")), vec![]),
        ("sample lighting".into(), format!("{scene}\n{}", read("sample_lighting")), vec![]),
    ];
    // The DDA split shares the exact source assembly with the runtime.
    if std::path::Path::new("src/shaders/dda_trace.wgsl").is_file() {
        let dda_trace = format!("{world_scene}\n{gbuffer}\n{}", read("dda_trace"));
        for entry in ["dda_primary", "dda_sun", "dda_reflect"] {
            sources.push((format!("DDA {entry}"), dda_trace.clone(), vec![entry]));
        }
        let dda_common = common.replace("reflection_radiance(origin, direction, distance)", "select(dda_cached_mirror, dda_cached_behind, exit_ray)");
        let mut dda_world = world.clone();
        let start = dda_world.find("    var shadow = 0.0;\n    if (SHADOW_FROM_BUFFER)").expect("world shadow branch");
        let end = start + dda_world[start..].find("    if (!terrain_sun_uses_shading_normal(natural) && frame.params.w >= 0.0)").expect("world shadow end");
        dda_world.replace_range(start..end,"    var shadow = shadow_in;\n    if (frame.params.w < 0.0) {\n        let surface = p + n * 0.05;\n        shadow = mix(sun_sky_access(surface), far_sun_access(surface), far_shadow_fade(hit.t));\n    }\n");
        sources.push(("DDA light".into(), format!("{prefix}\n{dda_common}\n{dda_world}\n{gbuffer}\n{}", read("dda_light")), vec!["vs_fullscreen", "fs_world_dda"]));
    }

    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    // Stable ordering, keyed by source rather than a manually maintained runtime label.
    let mut artifacts = std::collections::BTreeMap::new();
    let mut stage_count = 0usize;
    for (name, source, entries) in sources {
        let source = if entries.is_empty() {
            shader_shake::shake(&source)
        } else {
            shader_shake::shake_selected(&source, &entries)
        };
        let key = format!("{:x}", Sha256::digest(source.as_bytes()));
        if artifacts.contains_key(&key) { continue; }
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
        let info = validator().validate(&module).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
        if !entries.is_empty() {
            for entry in &entries {
                assert!(module.entry_points.iter().any(|ep| ep.name == *entry), "{name}: missing selected entry {entry}");
            }
            assert_eq!(module.entry_points.len(), entries.len(), "{name}: extra entry points");
        }
        let ir = bincode::serialize(&module).unwrap_or_else(|e| panic!("{name} serialize IR: {e}"));
        let decoded: naga::Module = bincode::deserialize(&ir).unwrap_or_else(|e| panic!("{name} deserialize IR: {e}"));
        validator().validate(&decoded).unwrap_or_else(|e| panic!("{name} decoded IR: {e}"));
        let ir_path = format!("shader_{key}.naga");
        std::fs::write(out.join(&ir_path), ir).unwrap();

        // Offline, produce portable SPIR-V for each entry independently. Preserve specialization
        // in the actual runtime IR, and use the explicit constants for the known variants.
        // Runtime still creates a device-specific pipeline through wgpu.
        for entry in &module.entry_points {
            let mut constants = naga::back::PipelineConstants::default();
            for (_, value) in module.overrides.iter() {
                let Some(override_name) = value.name.as_deref() else { continue; };
                let configured = match override_name {
                    "HARDWARE_TRAVERSAL" => Some((entry.name.starts_with("rt_") || entry.name == "gi_trace_rt") as u8 as f64),
                    "SHADOW_FROM_BUFFER" => Some((entry.name == "fs_world_rt" || entry.name == "fs_world_dda") as u8 as f64),
                    "EVALUATE_SHADOWS" => Some((!entry.name.ends_with("_geometry")) as u8 as f64),
                    _ => None,
                };
                if let Some(value) = configured {
                    constants.insert(override_name.to_owned(), value);
                }
            }
            let specialized = naga::back::pipeline_constants::process_overrides(
                &module, &info, Some((entry.stage, &entry.name)), &constants);
            let result = match specialized {
                Ok((module, info)) => {
                    let pipeline = naga::back::spv::PipelineOptions { shader_stage: entry.stage, entry_point: entry.name.clone() };
                    naga::back::spv::write_vec(&module, &info, &spirv_options(), Some(&pipeline)).map_err(|e| e.to_string())
                }
                Err(error) => Err(error.to_string()),
            };
            match result {
                Ok(words) => {
                    std::fs::write(out.join(format!("shader_{key}_{}.spv", entry.name)), spirv_bytes(words)).unwrap();
                    stage_count += 1;
                }
                // A portable SPIR-V backend may not implement an experimental capability yet.
                // Keep the already validated IR rather than break builds on other backends.
                Err(error) => println!("cargo:warning={name}/{}: portable SPIR-V unavailable ({error}); retaining validated Naga IR", entry.name),
            }
        }

        // For the selected DDA passes the runtime explicitly promises default constants.
        // Bake those defaults out of the IR; its other variants may still need overrides,
        // so retain the original Naga module as the fallback. Other RT passes have non-default
        // specialization constants and must never accidentally use a default-only binary.
        let default_only = !module.overrides.is_empty() && name.starts_with("DDA ");
        let spv_path = if (module.overrides.is_empty() || default_only) && name != "RT probe" {
            let constants = naga::back::PipelineConstants::default();
            let portable = naga::back::pipeline_constants::process_overrides(&module, &info, None, &constants)
                .map_err(|error| error.to_string())
                .and_then(|(module, info)| naga::back::spv::write_vec(&module, &info, &spirv_options(), None)
                    .map_err(|error| error.to_string()));
            match portable {
                Ok(words) => {
                    let options = naga::front::spv::Options { adjust_coordinate_space: false, strict_capabilities: true, block_ctx_dump_prefix: None };
                    let parsed = naga::front::spv::Frontend::new(words.iter().copied(), &options).parse();
                    match parsed {
                        Ok(parsed) if validator().validate(&parsed).is_ok()
                            && module.entry_points.len() == parsed.entry_points.len()
                            && module.entry_points.iter().all(|entry| parsed.entry_points.iter().any(|candidate| entry.name == candidate.name && entry.stage == candidate.stage)) => {
                            let path = format!("shader_{key}.spv");
                            std::fs::write(out.join(&path), spirv_bytes(words)).unwrap();
                            Some(path)
                        }
                        _ => {
                            println!("cargo:warning={name}: SPIR-V round-trip not supported; retaining validated Naga IR");
                            None
                        }
                    }
                }
                Err(error) => {
                    println!("cargo:warning={name}: SPIR-V module unavailable ({error}); retaining validated Naga IR");
                    None
                }
            }
        } else { None };
        let spv = spv_path.map_or_else(|| "None".to_owned(), |path| format!("Some(include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{path}\")))"));
        artifacts.insert(key.clone(), format!("({key:?}, {name:?}, include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{ir_path}\")), {spv}, {default_only}),\n"));
    }
    let entries = artifacts.values().cloned().collect::<String>();
    std::fs::write(out.join("shader_artifacts.rs"), format!("&[\n{entries}]\n")).unwrap();
    println!("cargo:warning=Prepared {} shader modules and {stage_count} portable SPIR-V stages at build time", artifacts.len());
}

fn validator() -> naga::valid::Validator {
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
}

/// SPIR-V source input to wgpu expects the original NDC-Y-up coordinates. Leave backend viewport
/// conversion and fragment-depth clamping to wgpu, and keep the writer's default safety checks.
fn spirv_options() -> naga::back::spv::Options<'static> {
    let mut options = naga::back::spv::Options::default();
    options.lang_version = (1, 5);
    options.flags.remove(naga::back::spv::WriterFlags::DEBUG
        | naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE
        | naga::back::spv::WriterFlags::CLAMP_FRAG_DEPTH);
    options
}

fn spirv_bytes(words: Vec<u32>) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}
