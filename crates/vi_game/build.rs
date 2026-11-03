//! Embeds the git commit into the executable so diagnostic logs identify the build.
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn main() {
    let build_id = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    println!("cargo:rustc-env=VI_ASSET_BUILD_ID={build_id}");
    println!("cargo:rerun-if-env-changed=VI_IMPOSTOR_BAKER");
    println!("cargo:rerun-if-changed=../../assets/impostors.ron");
    let backend=std::env::var("VI_IMPOSTOR_BAKER").unwrap_or_else(|_| "auto".into());
    let manifest=std::fs::read_to_string("../../assets/impostors.ron").expect("reading impostor manifest");
    let entries:Vec<vi_render::impostor_bake::BakeEntry>=ron::from_str(&manifest).expect("parsing impostor manifest");
    let out=std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let registry=vi_render::impostor_bake::bake_manifest(&entries,std::path::Path::new("../.."),&out,&backend).expect("generating build-time impostors");
    std::fs::write(out.join("impostor_registry.rs"),registry).expect("writing embedded impostor registry");

    let commit = git(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".into());
    // Uncommitted edits make the commit alone ambiguous; the executable hash tells builds apart.
    let dirty = git(&["status", "--porcelain"]).is_some_and(|status| !status.is_empty());
    println!("cargo:rustc-env=VI_GIT_COMMIT={commit}{}", if dirty { "+dirty" } else { "" });
    // Any source or git change re-evaluates the dirty flag.
    for path in ["../../crates", "../../assets", "../../Cargo.lock"] {
        println!("cargo:rerun-if-changed={path}");
    }
    for name in ["HEAD", "index"] {
        if let Some(path) = git(&["rev-parse", "--git-path", name]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
}
