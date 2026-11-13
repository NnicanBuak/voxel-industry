#[path = "src/shader_shake.rs"]
mod shader_shake;

// Shader validation is part of building: no GPU, window or test execution is needed.
fn main() {
    let read = |name: &str| {
        let path = format!("src/shaders/{name}.wgsl");
        println!("cargo:rerun-if-changed={path}");
        println!("cargo:rerun-if-changed=src/shader_shake.rs");
        std::fs::read_to_string(path).unwrap()
    };
    let common = format!("{}\n{}\n{}\n{}", read("common"), read("voxel_normal_cache"), read("voxel_normals"), read("material_detail"));
    let rt_common = common.replace("// HW_RESIDENT_BODY", &read("rt_resident"));
    let world = read("world");
    let cached = format!(
        "const BUILDING_GRID_INV: f32 = 0.2;\n{common}\n{world}\n{}",
        read("cached")
    );
    let rt = format!("const BUILDING_GRID_INV: f32 = 0.2;
{common}
{world}
{}", read("rt_gbuffer"));
    let rt_trace = format!("enable wgpu_ray_query;\n{rt}\n{}", read("rt_trace"))
        .replace(&common, &rt_common);
    for (name, source) in [
        ("voxel normal pages", format!("const BUILDING_GRID_INV: f32 = 0.2;\n{}\n{}", common.replace("var<storage, read> voxel_normal_data:", "var<storage, read_write> voxel_normal_data:"), read("voxel_normal_update"))),
        ("RT trace", rt_trace.clone()),
        ("RT GI", format!("{rt_trace}\n{}", read("rt_gi"))),
        ("RT light", format!("{rt}
{}", read("rt_light"))),
        ("impostor bake",read("impostor_bake")),
        ("impostor",format!("const BUILDING_GRID_INV: f32 = 0.2;\n{common}\n{}\n{}\n{}\n{}",read("model_lighting"),read("impostor_dither"),read("impostor_surface"),read("impostor"))),
        ("vortex", read("vortex")),
        ("taa", read("taa")),
        ("model shadow", format!("{}\n{}\n{}\n{}\n{}",read("impostor_dither"),read("model_build"),read("virtual_texture"),read("virtual_texture_sample"),read("model_shadow"))),
        ("impostor shadow",format!("{}\n{}\n{}\n{}",read("model_lighting").split("fn shade_model_surface").next().unwrap(),read("impostor_dither"),read("impostor_surface"),read("impostor_shadow"))),
        ("voxel particles and smoke", format!("const BUILDING_GRID_INV: f32 = 0.2;\n{common}\n{}", read("particles"))),
        ("glTF PBR and SVT feedback", format!("const BUILDING_GRID_INV: f32 = 0.2;\n{common}\n{}", format!("{}\n{}\n{}\n{}\n{}\n{}\n{}", read("impostor_dither"),read("model_build"),read("model_lighting"),read("virtual_texture"),read("virtual_texture_sample"),read("model"),read("vt_feedback")))),
        ("cached", cached.clone()),
        ("GI", format!("{cached}\n{}", read("cached_gi"))),
        ("HVIC", format!("{cached}\n{}", read("hvic"))),
        ("clipmaps", format!("{common}\n{}", read("clipmaps"))),
        ("objects and rock fragments", format!("const BUILDING_GRID_INV: f32 = 0.2;\n{common}\n{}", read("objects"))),
        ("composite", format!("const BUILDING_GRID_INV: f32 = 0.2;\n{common}\n{}", read("composite"))),
    ] {
        // The runtime hands naga the shaken text, so validate exactly that.
        let source = shader_shake::shake(&source);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
    }
}
