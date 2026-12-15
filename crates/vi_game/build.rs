//! Embeds the git commit into the executable so diagnostic logs identify the build.
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn main() {
    #[cfg(feature = "eos")]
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

#[cfg(feature = "eos")]
fn build_eos() {
    use std::{env, path::PathBuf};

    assert_eq!(env::var("TARGET").unwrap(), "x86_64-pc-windows-msvc", "EOS currently supports Windows x64 MSVC");
    println!("cargo:rerun-if-env-changed=VI_EOS_SDK");
    let sdk = PathBuf::from(env::var_os("VI_EOS_SDK").expect("Set VI_EOS_SDK to the extracted EOS SDK directory"));
    let include = sdk.join("Include");
    let lib = sdk.join("Lib");
    let dll = sdk.join("Bin/EOSSDK-Win64-Shipping.dll");
    assert!(include.join("eos_sdk.h").is_file() && lib.join("EOSSDK-Win64-Shipping.lib").is_file() && dll.is_file(), "VI_EOS_SDK must contain the Windows x64 EOS headers, import library and DLL");
    println!("cargo:rerun-if-changed={}", include.display());
    println!("cargo:rerun-if-changed={}", lib.display());
    println!("cargo:rerun-if-changed={}", dll.display());
    cc::Build::new().file("src/eos/native.c").include(include).warnings(true).compile("vi_eos_native");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=EOSSDK-Win64-Shipping");
}
