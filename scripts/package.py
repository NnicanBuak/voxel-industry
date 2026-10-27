#!/usr/bin/env python3
"""Build the release executable for the host OS and package it into dist/<platform>/.

The folder holds the executable, the default assets (also embedded in the executable, which
restores missing ones at launch) and, on Windows, the DXC shader compiler DLLs: the DX12
backend cannot compile the render shaders without them (the game falls back to Vulkan if they
are missing). An archive of the folder is written next to it for transfer and CI artifacts.
Run on the OS you are building for; use scripts/build-all.py for every platform at once.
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


ROOT = Path(__file__).resolve().parent.parent
BIN = "voxel-industry"
# Assets the executable embeds and extracts beside itself (see vi_core::assets).
ASSETS = ("materials.ron", "world.ron")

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


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    parser.add_argument("--skip-build", action="store_true", help="Package the existing build output.")
    parser.add_argument("--dxc-to", metavar="DIR",
                        help="Windows only: copy the DXC DLLs into DIR (e.g. target/release for dev runs) and exit.")
    args = parser.parse_args()

    native_target, name, suffix = host_platform(platform.machine())
    target = args.target or native_target
    if args.target and args.target.split("-", 1)[0] != native_target.split("-", 1)[0]:
        # Same OS only: the archive format follows the host.
        name = args.target
    system = platform.system()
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

    output = ROOT / "dist"
    package = output / name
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
        subprocess.run(["strip", "--strip-debug", str(executable)], check=True)
    elif system == "Windows":
        dxc = fetch_dxc(dxc_arch)
        for dll in DXC_DLLS:
            shutil.copy2(dxc / dll, package / dll)
        (package / "licenses").mkdir()
        for notice in DXC_LICENSES:
            shutil.copy2(dxc / notice, package / "licenses" / notice)

    files = sorted(path for path in package.rglob("*") if path.is_file())
    top = f"{BIN}-{name}"
    if system == "Windows":
        archive = output / f"{top}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for file in files:
                zf.write(file, f"{top}/{file.relative_to(package).as_posix()}")
    else:
        # tar keeps the Unix executable bit that a bare download loses.
        archive = output / f"{top}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for file in files:
                tar.add(file, arcname=f"{top}/{file.relative_to(package).as_posix()}")

    archive.with_name(archive.name + ".sha256").write_text(
        f"{sha256_file(archive)}  {archive.name}\n", encoding="ascii",
    )
    print(f"Folder:  {package}")
    print(f"Archive: {archive}")


if __name__ == "__main__":
    sys.exit(main())
