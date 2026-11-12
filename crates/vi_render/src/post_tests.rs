//! Post-process checks that need no GPU: the Rust frame uniforms against the WGSL `Frame`, and a CPU
//! mirror of `tonemap_agx`.
use crate::renderer::FrameUniforms;

#[test]
fn frame_uniforms_match_the_wgsl_frame_size() {
    let read = |name: &str| std::fs::read_to_string(format!("{}/src/shaders/{name}.wgsl", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let source = format!("const BUILDING_GRID_INV: f32 = 0.2;\n{}\n{}\n{}\n{}",
        read("common"), read("voxel_normal_cache"), read("voxel_normals"), read("material_detail"));
    let module = naga::front::wgsl::parse_str(&source).expect("common shader parses");
    let frame = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("Frame")).expect("Frame struct").1;
    let naga::TypeInner::Struct { span, .. } = frame.inner else { panic!("Frame is a struct") };
    assert_eq!(span as usize, std::mem::size_of::<FrameUniforms>());
    assert_eq!(std::mem::size_of::<FrameUniforms>() % 16, 0);
}

/// Mirror of `tonemap_agx` in `common.wgsl`; keep the constants in step.
fn agx(x: [f32; 3]) -> [f32; 3] {
    let mul = |m: [[f32; 3]; 3], v: [f32; 3]| -> [f32; 3] {
        // `m` holds columns, as in WGSL.
        std::array::from_fn(|r| m[0][r] * v[0] + m[1][r] * v[1] + m[2][r] * v[2])
    };
    let to_rec2020 = [[0.6274040, 0.0690970, 0.0163916], [0.3292820, 0.9195400, 0.0880132], [0.0433136, 0.0113612, 0.8955950]];
    let from_rec2020 = [[1.6605, -0.1246, -0.0182], [-0.5876, 1.1329, -0.1006], [-0.0728, -0.0083, 1.1187]];
    let inset = [[0.856627153315983, 0.137318972929847, 0.11189821299995],
        [0.0951212405381588, 0.761241990602591, 0.0767994186031903], [0.0482516061458583, 0.101439036467562, 0.811302368396859]];
    let outset = [[1.1271005818144368, -0.1413297634984383, -0.14132976349843826],
        [-0.11060664309660323, 1.157823702216272, -0.11060664309660294], [-0.016493938717834573, -0.016493938717834257, 1.2519364065950405]];
    let (min_ev, max_ev) = (-12.47393f32, 4.026069f32);
    let mut v = mul(inset, mul(to_rec2020, x.map(|c| c.max(0.0))));
    v = v.map(|c| ((c.max(1e-10).log2() - min_ev) / (max_ev - min_ev)).clamp(0.0, 1.0));
    v = v.map(|c| {
        let (c2, c4) = (c * c, c * c * c * c);
        (15.5 * c4 * c2 - 40.14 * c4 * c + 31.96 * c4 - 6.868 * c2 * c + 0.4298 * c2 + 0.1191 * c - 0.00232).max(0.0)
    });
    v = v.map(|c| c.powf(1.3));
    let luma = 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
    v = v.map(|c| (luma + 1.25 * (c - luma)).max(0.0));
    let v = mul(outset, v).map(|c| c.max(0.0).powf(2.2));
    mul(from_rec2020, v).map(|c| c.clamp(0.0, 1.0))
}

#[test]
fn agx_maps_black_to_black_and_stays_in_range() {
    assert_eq!(agx([0.0; 3]), [0.0; 3]);
    for exp in -12..=8 {
        let x = 2f32.powi(exp);
        for out in agx([x, x * 0.5, x * 0.1]) {
            assert!((0.0..=1.0).contains(&out), "{x}: {out}");
        }
    }
    // Far above the range it saturates instead of overflowing.
    assert!(agx([1.0e6; 3]).iter().all(|c| (0.0..=1.0).contains(c)));
}

#[test]
fn agx_is_monotonic_on_grey() {
    let mut last = -1.0f32;
    for i in 0..=400 {
        let x = 2f32.powf(-10.0 + i as f32 * 0.04);
        let out = agx([x; 3])[1];
        assert!(out >= last - 1e-6, "dropped at {x}: {out} < {last}");
        last = out;
    }
    assert!(last > 0.9, "bright input reaches near white: {last}");
}
