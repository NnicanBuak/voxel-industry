#!/usr/bin/env python3
"""Build the host release and package it into dist/vX.Y.Z/<platform>/.

The folder holds the executable, the default assets (also embedded in the executable, which
restores missing ones at launch) and, on Windows, the DXC shader compiler DLLs: the DX12
backend cannot compile the render shaders without them (the game falls back to Vulkan if they
are missing). An archive of the folder is written next to it for transfer and CI artifacts.
Build natively or with a configured cross-toolchain; macOS packaging requires macOS.
Use scripts/build-all.py to combine local builds and macOS artifacts from CI.
"""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

from distribution import distribution_dir


ROOT = Path(__file__).resolve().parent.parent
BIN = "voxel-industry"
# Assets the executable embeds and extracts beside itself (see vi_core::assets).
ASSETS = ("materials.ron", "world.ron", "vacuum_vortex.ron")

# Official Microsoft release, pinned. The hash guards against a replaced download.
DXC_URL = "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.9.2609/dxc_2026_09_29.zip"
DXC_SHA256 = "ad31b1fc8443175d204f77a611fdb3ef2ec42759bdc2f1167368de24a4a7e7f1"
DXC_DLLS = ("dxcompiler.dll", "dxil.dll")
DXC_LICENSES = ("LICENSE-MS.txt", "LICENSE-LLVM.txt")


def host_platform(machine):
    """Returns (rust target, platform name, executable suffix) for the host OS."""
    arm = machine.lower() in ("arm64", "aarch64")
    arch = "arm64" if arm else "x64"
    system = platform.system()
    if system == "Windows":
        return (f"{'aarch64' if arm else 'x86_64'}-pc-windows-msvc", f"windows-{arch}", ".exe")
    if system == "Darwin":
        return (f"{'aarch64' if arm else 'x86_64'}-apple-darwin", f"macos-{arch}", "")
    if system == "Linux":
        return (f"{'aarch64' if arm else 'x86_64'}-unknown-linux-gnu", f"linux-{arch}", "")
    raise SystemExit(f"Unsupported host OS: {system}")


def target_platform(target):
    """Packaging follows the target OS, including when cross-compiling."""
    arch = "arm64" if target.startswith("aarch64-") else "x64"
    if not target.startswith(("x86_64-", "aarch64-")):
        raise SystemExit(f"Unsupported target architecture: {target}")
    if "-windows-" in target:
        return f"windows-{arch}", ".exe"
    if "-linux-" in target:
        return f"linux-{arch}", ""
    if target.endswith("-apple-darwin"):
        return f"macos-{arch}", ""
    raise SystemExit(f"Unsupported package target: {target}")


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_package(package, name):
    """Archives an existing package, including Unix executable permissions on Windows hosts."""
    output = package.parent
    files = sorted(path for path in package.rglob("*") if path.is_file())
    executable = package / (BIN + (".exe" if name.startswith("windows-") else ""))
    if not executable.is_file():
        raise SystemExit(f"Executable not found: {executable}")
    top = f"{BIN}-{name}"
    if name.startswith("windows-"):
        archive = output / f"{top}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in files:
                zf.write(file, f"{top}/{file.relative_to(package).as_posix()}")
    else:
        archive = output / f"{top}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for file in files:
                info = tar.gettarinfo(str(file), arcname=f"{top}/{file.relative_to(package).as_posix()}")
                info.mode = 0o755 if file == executable else 0o644
                with file.open("rb") as source:
                    tar.addfile(info, source)
    archive.with_name(archive.name + ".sha256").write_text(
        f"{sha256_file(archive)}  {archive.name}\n", encoding="ascii",
    )
    print(f"Folder:  {package}")
    print(f"Archive: {archive}")
    return archive


def require_linux_audio_development_files():
    """Fail early with install instructions when Linux's rodio/ALSA build dependency is absent."""
    if not shutil.which("pkg-config") or subprocess.run(
        ["pkg-config", "--exists", "alsa"], check=False
    ).returncode != 0:
        raise SystemExit(
            "Linux builds require pkg-config and the ALSA development package. "
            "On Ubuntu/WSL, install them with: sudo apt-get update && "
            "sudo apt-get install pkg-config libasound2-dev"
        )


def fetch_dxc(arch):
    """Downloads (once) and returns the directory holding the DXC files for `arch` (x64 or arm64)."""
    cache = ROOT / "target" / "dxc"
    out = cache / arch
    if all((out / name).is_file() for name in DXC_DLLS + DXC_LICENSES):
        return out
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "dxc.zip"
    if not archive.is_file() or sha256_file(archive) != DXC_SHA256:
        print(f"Downloading {DXC_URL}")
        urllib.request.urlretrieve(DXC_URL, archive)
    if sha256_file(archive) != DXC_SHA256:
        archive.unlink()
        raise SystemExit("DXC archive hash mismatch; refusing to use it")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for name in DXC_DLLS:
            (out / name).write_bytes(zf.read(f"bin/{arch}/{name}"))
        for name in DXC_LICENSES:
            (out / name).write_bytes(zf.read(name))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", help="Rust target triple; defaults to the host's native target.")
    parser.add_argument("--strip-tool", help="Target-compatible strip tool for Linux cross-compilation.")
    parser.add_argument("--skip-build", action="store_true", help="Package the existing build output.")
    parser.add_argument("--archive-only", choices=("windows-x64", "linux-x64", "macos-arm64"),
                        help="Archive an existing dist folder without rebuilding or changing its contents.")
    parser.add_argument("--dxc-to", metavar="DIR",
                        help="Windows only: copy the DXC DLLs into DIR (e.g. target/release for dev runs) and exit.")
    args = parser.parse_args()

    if args.archive_only:
        archive_package(distribution_dir(ROOT) / args.archive_only, args.archive_only)
        return

    native_target, name, suffix = host_platform(platform.machine())
    target = args.target or native_target
    name, suffix = target_platform(target)
    host_system = platform.system()
    system = "Windows" if name.startswith("windows-") else "Darwin" if name.startswith("macos-") else "Linux"
    if system == "Darwin" and host_system != "Darwin":
        raise SystemExit("macOS packaging requires Apple's SDK and signing tools; use the macOS workflow.")
    dxc_arch = "arm64" if target.startswith("aarch64") else "x64"

    if args.dxc_to:
        if system != "Windows":
            raise SystemExit("DXC is only used on Windows")
        dest = Path(args.dxc_to)
        dest.mkdir(parents=True, exist_ok=True)
        for dll in DXC_DLLS:
            shutil.copy2(fetch_dxc(dxc_arch) / dll, dest / dll)
        print(f"DXC DLLs copied to {dest}")
        return

    # Separate target dir keeps packaging independent of the caller's cargo config.
    target_dir = ROOT / "target" / "package"
    if not args.skip_build:
        if system == "Linux":
            require_linux_audio_development_files()
        if system == "Darwin":
            subprocess.run(["xcrun", "--find", "clang"], check=True)
        subprocess.run(["rustup", "target", "add", target], check=True)
        env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir))
        subprocess.run(
            ["cargo", "build", "--locked", "--release", "-p", "vi_game", "--target", target],
            cwd=ROOT, env=env, check=True,
        )
    binary = target_dir / target / "release" / f"{BIN}{suffix}"
    if not binary.is_file():
        raise SystemExit(f"Executable not found: {binary}")

    output = distribution_dir(ROOT)
    package = output / name
    if package.resolve().parent != output.resolve() or not output.resolve().is_relative_to((ROOT / "dist").resolve()):
        raise SystemExit(f"Refusing to replace package outside versioned dist/: {package}")
    # Enumerate files explicitly so a previous launch's settings/logs cannot leak in.
    shutil.rmtree(package, ignore_errors=True)
    (package / "assets").mkdir(parents=True)
    executable = package / f"{BIN}{suffix}"
    shutil.copy2(binary, executable)
    executable.chmod(0o755)
    for asset in ASSETS:
        shutil.copy2(ROOT / "assets" / asset, package / "assets" / asset)

    if system == "Darwin":
        # Never publish an executable of the wrong architecture.
        expected = "arm64" if target.startswith("aarch64") else "x86_64"
        arch = subprocess.check_output(["lipo", "-archs", str(executable)], text=True).strip()
        if arch != expected:
            raise SystemExit(f"Expected {expected} executable, got {arch!r}")
        # Ad-hoc signature only: Apple Silicon refuses unsigned binaries. No notarization.
        subprocess.run(["codesign", "--force", "--sign", "-", str(executable)], check=True)
        subprocess.run(["codesign", "--verify", "--strict", str(executable)], check=True)
    elif system == "Linux":
        # DWARF from the release profile (debug = 1) is ~90% of the ELF. The symbol table stays,
        # so crash backtraces in logs/ still name functions.
        strip = args.strip_tool or ("strip" if host_system == "Linux" else f"{target.split('-')[0]}-linux-gnu-strip")
        if not shutil.which(strip):
            raise SystemExit(f"Linux strip tool not found: {strip}; configure --strip-tool or build in WSL.")
        subprocess.run([strip, "--strip-debug", str(executable)], check=True)
    elif system == "Windows":
        dxc = fetch_dxc(dxc_arch)
        for dll in DXC_DLLS:
            shutil.copy2(dxc / dll, package / dll)
        (package / "licenses").mkdir()
        for notice in DXC_LICENSES:
            shutil.copy2(dxc / notice, package / "licenses" / notice)

    archive_package(package, name)


if __name__ == "__main__":
    sys.exit(main())
