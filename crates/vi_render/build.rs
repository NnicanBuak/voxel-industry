// Shader validation is part of building: no GPU, window or test execution is needed.
fn main() {
    let read = |name: &str| {
        let path = format!("src/shaders/{name}.wgsl");
        println!("cargo:rerun-if-changed={path}");
        std::fs::read_to_string(path).unwrap()
    };
    let common = read("common");
    let world = read("world").replace("// @smooth-voxel-dispatch", "smoothed = smooth_voxels();");
    let cached = format!(
        "const BUILDING_GRID_INV: f32 = 0.2;\n{common}\n{}\n{world}\n{}",
        read("raster"),
        read("cached")
    );
    for (name, source) in [
        ("vortex", read("vortex")),
        ("glTF PBR", format!("const BUILDING_GRID_INV: f32 = 0.2;\n{common}\n{}", read("model"))),
        ("cached", cached.clone()),
        ("GI", format!("{cached}\n{}", read("cached_gi"))),
        ("clipmaps", format!("{common}\n{}", read("clipmaps"))),
        ("composite", format!("const BUILDING_GRID_INV: f32 = 0.2;\n{common}\n{}", read("composite"))),
    ] {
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
