//! Guards the sun against shining through geometry (glTF models, tools).
//! The composite pass treats `depth <= 0` as sky; glare must be masked by that same test.

const COMPOSITE: &str = include_str!("shaders/composite.wgsl");

#[test]
fn glare_is_masked_by_sky() {
    let mask = COMPOSITE.find("let glare_mask = select(0.0, 1.0, is_sky);")
        .expect("glare mask derived from is_sky");
    let glare = COMPOSITE.find("let glare = ").expect("glare line");
    let line = COMPOSITE[glare..].lines().next().unwrap();
    assert!(mask < glare, "mask must be defined before use");
    assert!(line.contains("sun_glare(") && line.contains("* glare_mask"), "glare must be multiplied by the sky mask: {line}");
}

#[test]
fn disk_is_sky_only() {
    let disk = COMPOSITE.find("disk = sun_disk(").expect("sun disk");
    let guard = COMPOSITE[..disk].rfind("if (is_sky)").expect("sun disk guarded by is_sky");
    assert!(disk - guard < 80, "is_sky guard must directly wrap the sun disk");
}
