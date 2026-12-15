#[path = "src/shader_shake.rs"]
mod shader_shake;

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
        ("vortex", read("vortex")),
        ("taa", read("taa")),
        ("model shadow", format!("{}
{}", read("model_build"), read("model_shadow"))),
        ("voxel particles and smoke", format!("const BUILDING_GRID_INV: f32 = 0.2;\n{common}\n{}", read("particles"))),
        ("glTF PBR", format!("const BUILDING_GRID_INV: f32 = 0.2;\n{common}\n{}\n{}\n{}\n{}", read("model_build"), read("model_reflection"), read("model_lighting"), read("model"))),
        ("glTF PBR fallback", format!("const BUILDING_GRID_INV: f32 = 0.2;\n{common}\n{}\n{}\n{}\n{}", read("model_build"), shader_shake::MODEL_REFLECTION_FALLBACK, read("model_lighting"), read("model"))),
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
