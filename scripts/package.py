#!/usr/bin/env python3
"""Build the release executable for the host OS and package it into dist/.

The binary is self-contained: shaders and default assets are embedded and the assets
are extracted beside it on first launch, so the package holds the executable only.
Run on the OS you are building for; cross-OS builds are not supported.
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
import zipfile


ROOT = Path(__file__).resolve().parent.parent
BIN = "voxel-industry"


def host_platform(machine):
    """Returns (rust target, package name, executable suffix) for the host OS."""
    arm = machine.lower() in ("arm64", "aarch64")
    system = platform.system()
    if system == "Windows":
        return ("aarch64-pc-windows-msvc" if arm else "x86_64-pc-windows-msvc",
                f"{BIN}-windows-{'arm64' if arm else 'x64'}", ".exe")
    if system == "Darwin":
        return ("aarch64-apple-darwin" if arm else "x86_64-apple-darwin",
                f"{BIN}-macos-{'arm64' if arm else 'x64'}", "")
    if system == "Linux":
        return ("aarch64-unknown-linux-gnu" if arm else "x86_64-unknown-linux-gnu",
                f"{BIN}-linux-{'arm64' if arm else 'x64'}", "")
    raise SystemExit(f"Unsupported host OS: {system}")


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", help="Rust target triple; defaults to the host's native target.")
    parser.add_argument("--skip-build", action="store_true", help="Package the existing build output.")
    args = parser.parse_args()

    native_target, name, suffix = host_platform(platform.machine())
    target = args.target or native_target
    if args.target:
        # Same OS only: the package name and archive format follow the host.
        if args.target.split("-", 1)[0] != native_target.split("-", 1)[0]:
            name = f"{BIN}-{args.target}"
    is_mac = platform.system() == "Darwin"

    # Separate target dir keeps packaging independent of the caller's cargo config.
    target_dir = ROOT / "target" / "package"
    if not args.skip_build:
        if is_mac:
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
    output.mkdir(exist_ok=True)
    executable = output / f"{name}{suffix}"
    shutil.copy2(binary, executable)
    executable.chmod(0o755)

    if is_mac:
        # Never publish an executable of the wrong architecture.
        expected = "arm64" if target.startswith("aarch64") else "x86_64"
        arch = subprocess.check_output(["lipo", "-archs", str(executable)], text=True).strip()
        if arch != expected:
            raise SystemExit(f"Expected {expected} executable, got {arch!r}")
        # Ad-hoc signature only: Apple Silicon refuses unsigned binaries. No notarization.
        subprocess.run(["codesign", "--force", "--sign", "-", str(executable)], check=True)
        subprocess.run(["codesign", "--verify", "--strict", str(executable)], check=True)

    # The archive keeps the Unix executable bit that a bare download loses.
    if platform.system() == "Windows":
        archive = output / f"{name}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(executable, executable.name)
    else:
        archive = output / f"{name}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(executable, arcname=f"{name}/{executable.name}")

    for artifact in (executable, archive):
        artifact.with_name(artifact.name + ".sha256").write_text(
            f"{sha256_file(artifact)}  {artifact.name}\n", encoding="ascii",
        )
    print(f"Executable: {executable}")
    print(f"Archive:    {archive}")


if __name__ == "__main__":
    sys.exit(main())
