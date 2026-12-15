//! Embeds the git commit into the executable so diagnostic logs identify the build.
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn main() {
    if std::env::var("TARGET").as_deref() == Ok("x86_64-pc-windows-msvc") {
        build_eos();
    }
    let build_id = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    println!("cargo:rustc-env=VI_ASSET_BUILD_ID={build_id}");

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

fn build_eos() {
    use std::{env, path::PathBuf};
    println!("cargo:rerun-if-env-changed=VI_EOS_SDK");
    let sdk = env::var_os("VI_EOS_SDK").filter(|path| !path.is_empty())
        .map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\EOS\SDK"));
    let include = sdk.join("Include");
    let lib = sdk.join("Lib");
    let dll = sdk.join("Bin/EOSSDK-Win64-Shipping.dll");
    assert!(include.join("eos_sdk.h").is_file() && lib.join("EOSSDK-Win64-Shipping.lib").is_file() && dll.is_file(), "EOS SDK not found or incomplete at {}. Install the Windows x64 SDK there or set VI_EOS_SDK to its root.", sdk.display());
    println!("cargo:rerun-if-changed={}", include.display());
    println!("cargo:rerun-if-changed={}", lib.display());
    println!("cargo:rerun-if-changed={}", dll.display());
    cc::Build::new().file("src/eos/native.c").include(include).warnings(true).compile("vi_eos_native");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=EOSSDK-Win64-Shipping");

    // Cargo sets OUT_DIR to <target>/<profile>/build/<package-hash>/out,
    // also for custom target directories and explicit target triples.
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    let profile = out.ancestors().nth(3).expect("Cargo profile directory");
    let contents = std::fs::read(&dll).expect("Read EOS runtime DLL");
    for directory in [profile.to_path_buf(), profile.join("deps")] {
        std::fs::create_dir_all(&directory).expect("Create Cargo output directory");
        let destination = directory.join("EOSSDK-Win64-Shipping.dll");
        if std::fs::read(&destination).ok().as_deref() != Some(contents.as_slice()) {
            std::fs::copy(&dll, &destination).unwrap_or_else(|error| {
                panic!("Copy EOS DLL to {}: {error}", destination.display())
            });
        }
        // A deleted runtime DLL also invalidates this build script's fingerprint.
        println!("cargo:rerun-if-changed={}", destination.display());
    }
}
