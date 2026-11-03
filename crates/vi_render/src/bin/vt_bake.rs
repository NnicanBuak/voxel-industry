//! Offline SVT baker for glTF/GLB models.
//!
//! `cargo run -p vi_render --bin vt-bake --release -- [--out DIR] [--zstd LEVEL] MODEL...`
//! writes `DIR/<model stem>.vtmeta` and `.vtpack` (DIR defaults to `assets/vt`). The game picks
//! them up for models of the same name; re-bake whenever the model changes.
use anyhow::{bail, Context, Result};
use std::{path::PathBuf, time::Instant};
use vi_render::{vt::BakeOptions, ModelAsset};

fn main() -> Result<()> {
    let mut out = PathBuf::from("assets/vt");
    let mut options = BakeOptions::default();
    let mut models = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = args.next().context("--out needs a directory")?.into(),
            "--zstd" => options.zstd_level = args.next().context("--zstd needs a level")?.parse()?,
            "-h" | "--help" => {
                println!("usage: vt-bake [--out DIR] [--zstd LEVEL] MODEL.glb|MODEL.gltf...");
                return Ok(());
            }
            _ => models.push(PathBuf::from(arg)),
        }
    }
    if models.is_empty() {
        bail!("no models given; usage: vt-bake [--out DIR] [--zstd LEVEL] MODEL...");
    }
    let mut failed = 0;
    for model in models {
        let start = Instant::now();
        let result = ModelAsset::load(&model).and_then(|asset| {
            let stem = model.file_stem().context("model path has no file name")?;
            let meta = out.join(stem).with_extension("vtmeta");
            vi_render::vt::bake_model(&asset, &meta, options).map(|report| (meta, report))
        });
        match result {
            Ok((meta, r)) => println!(
                "{}: {} stacks, {} tiles, {} page layers, {:.1} MiB raw → {:.1} MiB packed in {:.1} s → {}",
                model.display(), r.stacks, r.tiles, r.pages,
                r.raw_bytes as f64 / 1048576.0, r.pack_bytes as f64 / 1048576.0,
                start.elapsed().as_secs_f32(), meta.display()
            ),
            Err(error) => {
                eprintln!("{}: {error:#}", model.display());
                failed += 1;
            }
        }
    }
    if failed > 0 {
        bail!("{failed} model(s) failed");
    }
    Ok(())
}
