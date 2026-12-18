//! Tree-shaking checks: every assembled shader still validates, and an edit to one helper in
//! `common.wgsl` only changes the sources of the shaders that use it.
use crate::shader_shake::shake;

const GRID: &str = "const BUILDING_GRID_INV: f32 = 0.2;\n";

fn read(name: &str) -> String {
    let path = format!("{}/src/shaders/{name}.wgsl", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(path).unwrap()
}

/// Mirrors `build.rs` and the runtime assembly sites: one entry per shader module, built on top
/// of the given `common` text (the concatenation behind `shader_src::COMMON`).
fn module_sources(common: &str) -> Vec<(&'static str, String)> {
    let world = read("world");
    let cached = format!("{GRID}{common}\n{world}\n{}", read("cached"));
    let rt = format!("{GRID}{common}\n{world}\n{}", read("rt_gbuffer"));
    let rt_common = common.replace("// HW_RESIDENT_BODY", &read("rt_resident"));
    let rt_trace = format!("enable wgpu_ray_query;\n{rt}\n{}", read("rt_trace")).replace(common, &rt_common);
    let model_all = [read("model_build"), read("model_reflection"), read("model_lighting"), read("model")].join("\n");
    let model_fallback = [read("model_build"), crate::shader_shake::MODEL_REFLECTION_FALLBACK.to_owned(), read("model_lighting"), read("model")].join("\n");
    vec![
        ("voxel normal pages", format!("{GRID}{}\n{}", common.replace("var<storage, read> voxel_normal_data:", "var<storage, read_write> voxel_normal_data:"), read("voxel_normal_update"))),
        ("RT trace", rt_trace.clone()),
        ("RT GI", format!("{rt_trace}\n{}", read("rt_gi"))),
        ("RT light", format!("{rt}\n{}", read("rt_light"))),
        ("particles", format!("{GRID}{common}\n{}", read("particles"))),
        ("glTF PBR", format!("{GRID}{common}\n{model_all}")),
        ("glTF PBR fallback", format!("{GRID}{common}\n{model_fallback}")),
        ("cached", cached.clone()),
        ("GI", format!("{cached}\n{}", read("cached_gi"))),
        ("HVIC", format!("{cached}\n{}", read("hvic"))),
        ("clipmaps", format!("{common}\n{}", read("clipmaps"))),
        ("objects", format!("{GRID}{common}\n{}", read("objects"))),
        ("composite", format!("{GRID}{common}\n{}", read("composite"))),
        ("world", format!("{GRID}{common}\n{world}")),
        ("sample lighting", format!("{GRID}{common}\n{}", read("sample_lighting"))),
        ("history seed", format!("{GRID}{common}\n{}", read("history_seed"))),
    ]
}

fn common() -> String {
    crate::shader_src::COMMON.to_owned()
}

fn validate(name: &str, source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
}

#[test]
fn every_shaken_module_validates() {
    let (mut before, mut after) = (0, 0);
    for (name, source) in module_sources(&common()) {
        let shaken = shake(&source);
        validate(name, &shaken);
        before += source.len();
        after += shaken.len();
        assert!(shaken.len() < source.len(), "{name}: nothing was removed");
    }
    println!("assembled WGSL bytes over all modules: {before} -> {after}");
}

#[test]
fn shaking_is_idempotent_and_ignores_comments() {
    for (name, source) in module_sources(&common()) {
        let once = shake(&source);
        assert_eq!(once, shake(&once), "{name}");
        assert_eq!(once, shake(&format!("// extra\n/* a /* nested */ b */\n{source}")), "{name}");
    }
}

fn changed_modules(from: &str, to: &str) -> Vec<&'static str> {
    let a = module_sources(&common());
    let edited = common().replacen(from, to, 1);
    assert_ne!(edited, common(), "edit target not found: {from}");
    let b = module_sources(&edited);
    a.iter().zip(&b).filter(|(x, y)| shake(&x.1) != shake(&y.1)).map(|(x, _)| x.0).collect()
}

#[test]
fn editing_one_fog_function_recompiles_only_its_users() {
    let total = module_sources(&common()).len();
    // Unshaken, the source text of every module changes.
    let raw_changed = {
        let edited = common().replacen("return base * (fog_tint(c) * lit", "return base * 1.0001 * (fog_tint(c) * lit", 1);
        let a = module_sources(&common());
        let b = module_sources(&edited);
        a.iter().zip(&b).filter(|(x, y)| x.1 != y.1).count()
    };
    let changed = changed_modules("return base * (fog_tint(c) * lit", "return base * 1.0001 * (fog_tint(c) * lit");
    println!("fog_radiance edit: unshaken {raw_changed}/{total} modules change, shaken {}/{total}: {changed:?}", changed.len());
    assert_eq!(raw_changed, total);
    assert!(changed.contains(&"composite"));
    assert!(changed.len() * 2 <= total, "an edit to a fog helper should not touch most modules: {changed:?}");
}

#[test]
fn editing_a_comment_changes_nothing() {
    assert!(changed_modules("// Fog phase for the cosine", "// Edited fog phase for the cosine").is_empty());
}

#[test]
fn selecting_entry_points_excludes_unrelated_shader_chains() {
    let source = "
        override selected_value: f32 = 1.0;
        fn selected_helper() -> f32 { return selected_value; }
        fn unrelated_helper() -> f32 { return 7.0; }
        @fragment fn selected() -> @location(0) vec4f { return vec4f(selected_helper()); }
        @fragment fn unrelated() -> @location(0) vec4f { return vec4f(unrelated_helper()); }
    ";
    let selected = crate::shader_shake::shake_selected(source, &["selected"]);
    assert!(selected.contains("selected_helper"));
    assert!(selected.contains("selected_value"));
    assert!(!selected.contains("unrelated_helper"));
    assert!(!selected.contains("fn unrelated"));
    let module = naga::front::wgsl::parse_str(&selected).unwrap();
    assert_eq!(module.entry_points.len(), 1);
    assert_eq!(module.entry_points[0].name, "selected");
}

#[test]
fn windows_line_endings_do_not_change_shader_sources() {
    for (name, source) in module_sources(&common()) {
        let lf = source.replace("\r\n", "\n");
        assert_eq!(shake(&lf), shake(&lf.replace('\n', "\r\n")), "{name}");
    }
    let inv = vi_core::units::BUILDING_BLOCK_VOXELS.recip();
    let common = common().replace("\r\n", "\n");
    let world = read("world").replace("\r\n", "\n");
    let gbuffer = read("rt_gbuffer").replace("\r\n", "\n");
    let light = read("dda_light").replace("\r\n", "\n");
    let crlf = |source: &str| source.replace('\n', "\r\n");
    let assemble = crate::shader_shake::dda_light_source;
    let a = assemble(inv, &common, &world, &gbuffer, &light);
    let b = assemble(inv, &crlf(&common), &crlf(&world), &crlf(&gbuffer), &crlf(&light));
    let selected = ["vs_fullscreen", "fs_world_dda"];
    let a = crate::shader_shake::shake_selected(&a, &selected);
    let b = crate::shader_shake::shake_selected(&b, &selected);
    assert_eq!(a, b);
    validate("DDA light CRLF", &b);
}
