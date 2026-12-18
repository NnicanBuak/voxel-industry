//! Embeds the git commit into the executable so diagnostic logs identify the build.
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn main() {
    build_eos();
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
    println!("cargo:rustc-check-cfg=cfg(vi_eos)");
    for name in ["VI_EOS_SDK", "VI_EOS_OFFLINE"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let target = env::var("TARGET").expect("Cargo TARGET");
    let (library, runtime, windows, rpath) = match target.as_str() {
        "x86_64-pc-windows-msvc" => ("EOSSDK-Win64-Shipping", "EOSSDK-Win64-Shipping.dll", true, None),
        "x86_64-unknown-linux-gnu" => ("EOSSDK-Linux-Shipping", "libEOSSDK-Linux-Shipping.so", false, Some("$ORIGIN")),
        "aarch64-unknown-linux-gnu" => ("EOSSDK-LinuxArm64-Shipping", "libEOSSDK-LinuxArm64-Shipping.so", false, Some("$ORIGIN")),
        "x86_64-apple-darwin" | "aarch64-apple-darwin" => ("EOSSDK-Mac-Shipping", "libEOSSDK-Mac-Shipping.dylib", false, Some("@loader_path")),
        _ => return,
    };
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    let profile = out.ancestors().nth(3).expect("Cargo profile directory");
    let marker = profile.join("vi-eos-runtime.txt");
    if env::var("VI_EOS_OFFLINE").as_deref() == Ok("1") {
        if marker.exists() {
            std::fs::remove_file(&marker).expect("Remove stale EOS build marker");
        }
        println!("cargo:warning=EOS explicitly disabled for offline development/test build");
        return;
    }
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("Cargo manifest"));
    let cache = manifest.join("../../target/eos-sdk/1.20.1.3/SDK");
    let sdk = env::var_os("VI_EOS_SDK").filter(|path| !path.is_empty()).map(PathBuf::from)
        .unwrap_or_else(|| {
            if cache.join("Include/eos_sdk.h").is_file() {
                cache
            } else if windows {
                PathBuf::from(r"C:\EOS\SDK")
            } else if PathBuf::from("/mnt/c/EOS/SDK/Include/eos_sdk.h").is_file() {
                PathBuf::from("/mnt/c/EOS/SDK")
            } else {
                env::var_os("HOME").map(PathBuf::from).unwrap_or_default().join("EOS/SDK")
            }
        });
    let include = sdk.join("Include");
    let bin = sdk.join("Bin");
    let link_dir = if windows { sdk.join("Lib") } else { bin.clone() };
    let source = bin.join(runtime);
    let link_file = if windows { link_dir.join(format!("{library}.lib")) } else { source.clone() };
    assert!(include.join("eos_sdk.h").is_file() && source.is_file() && link_file.is_file(),
        "EOS SDK incomplete at {} for {target}. Run scripts/package.py to install the pinned desktop SDK, set VI_EOS_SDK, or explicitly set VI_EOS_OFFLINE=1 for offline development/tests.", sdk.display());
    println!("cargo:rerun-if-changed={}", include.display());
    println!("cargo:rerun-if-changed={}", link_file.display());
    println!("cargo:rerun-if-changed={}", source.display());
    let mut native = cc::Build::new();
    native.file("src/eos/native.c").include(&include).warnings(true);
    if !windows { native.flag_if_supported("-std=c11"); }
    native.compile("vi_eos_native");
    println!("cargo:rustc-cfg=vi_eos");
    println!("cargo:rustc-link-search=native={}", std::path::absolute(&link_dir).expect("EOS link directory").display());
    println!("cargo:rustc-link-lib=dylib={library}");
    if let Some(rpath) = rpath {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{rpath}");
    }

    // Keep the correct redistributable beside ordinary cargo and test executables.
    let contents = std::fs::read(&source).expect("Read EOS runtime");
    for directory in [profile.to_path_buf(), profile.join("deps")] {
        std::fs::create_dir_all(&directory).expect("Create Cargo output directory");
        let destination = directory.join(runtime);
        if std::fs::read(&destination).ok().as_deref() != Some(contents.as_slice()) {
            std::fs::copy(&source, &destination).unwrap_or_else(|error| {
                panic!("Copy EOS runtime to {}: {error}", destination.display())
            });
        }
        println!("cargo:rerun-if-changed={}", destination.display());
    }
    std::fs::write(&marker, runtime).expect("Write EOS build marker");
    println!("cargo:rerun-if-changed={}", marker.display());
}
