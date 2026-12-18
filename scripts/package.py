#!/usr/bin/env python3
"""Build a host package into dist/{release,debug}-vX.Y.Z/<platform>/.

The folder holds the executable, the default assets (also embedded in the executable, which
restores them on the first launch of a new build, then preserves edits until the next build).
Windows x64 builds include the EOS runtime DLL next to the executable. Windows builds render
through Vulkan only; DirectX 12 is not supported, so no shader compiler DLLs ship. An archive of the folder is written next to it for
transfer and CI artifacts.
Build natively or with a configured cross-toolchain; macOS packaging requires macOS.
Use scripts/build-all.py for local builds or --release for all platform packages and publication.
"""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile

from distribution import distribution_dir, report_process_failure


ROOT = Path(__file__).resolve().parent.parent
BIN = "voxel-industry"
EOS_DLL = "EOSSDK-Win64-Shipping.dll"
EOS_TARGET = "x86_64-pc-windows-msvc"
# Assets the executable embeds and extracts beside itself (see vi_core::assets).
ASSETS = ("materials.ron",)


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
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def archive_package(package, name):
    """Archives an existing package, including Unix executable permissions on Windows hosts."""
    output = package.parent
    files = sorted(path for path in package.rglob("*") if path.is_file())
    executable = package / (BIN + (".exe" if name.startswith("windows-") else ""))
    if not executable.is_file():
        raise SystemExit(f"Executable not found: {executable}")
    if name == "windows-x64" and not (package / EOS_DLL).is_file():
        raise SystemExit(f"EOS runtime DLL not found: {package / EOS_DLL}")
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


def rust_version(version):
    """Compare numeric Rust releases rather than lexicographic strings."""
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:\s|$)", version)
    return tuple(map(int, match.groups())) if match else None


def select_rust_toolchain():
    """Use one Rustup toolchain for both rustc and Cargo, regardless of PATH."""
    required = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["rust-version"]
    minimum = rust_version(required)
    if minimum is None:
        raise SystemExit(f"Invalid workspace rust-version: {required}")
    rustup = shutil.which("rustup")
    if rustup is None:
        candidate = Path.home() / ".cargo" / "bin" / ("rustup.exe" if os.name == "nt" else "rustup")
        if candidate.is_file():
            rustup = str(candidate)
        else:
            raise SystemExit("Install Rustup from https://rustup.rs/ before building packages.")

    def compiler_version(toolchain):
        result = subprocess.run([rustup, "run", toolchain, "rustc", "--version"],
                                cwd=ROOT, text=True, capture_output=True, check=False)
        return rust_version(result.stdout.removeprefix("rustc ")) if result.returncode == 0 else None

    active = subprocess.run([rustup, "show", "active-toolchain"], cwd=ROOT,
                            text=True, capture_output=True, check=False)
    toolchain = active.stdout.split()[0] if active.returncode == 0 and active.stdout.split() else None
    version = compiler_version(toolchain) if toolchain else None
    if version is None or version < minimum:
        # Keep the user's default and other projects unchanged. Reuse an installed
        # minimum-version toolchain, or install just that version when necessary.
        toolchain = required
        version = compiler_version(toolchain)
        if version is None or version < minimum:
            print(f"Installing Rust {required} for this build (workspace minimum).", flush=True)
            subprocess.run([rustup, "toolchain", "install", toolchain, "--profile", "minimal"],
                           cwd=ROOT, check=True)
            version = compiler_version(toolchain)
            if version is None or version < minimum:
                raise SystemExit(f"Rust {required} or newer is required; Rustup installation did not provide it.")
    print(f"Rust toolchain: {toolchain} ({'.'.join(map(str, version))})", flush=True)
    return rustup, toolchain


def prepare_build_toolchain(target, system):
    """Check OS dependencies and prepare the target before compiling."""
    if system == "Linux":
        require_linux_audio_development_files()
    if system == "Darwin":
        subprocess.run(["xcrun", "--find", "clang"], check=True)
    rustup, toolchain = select_rust_toolchain()
    subprocess.run([rustup, "target", "add", "--toolchain", toolchain, target],
                   cwd=ROOT, check=True)
    return [rustup, "run", toolchain, "cargo"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--debug", action="store_true", help="Package the Cargo dev profile and preserve debug symbols.")
    parser.add_argument("--target", help="Rust target triple; defaults to the host's native target.")
    parser.add_argument("--strip-tool", help="Target-compatible strip tool for Linux cross-compilation.")
    parser.add_argument("--check-toolchain", action="store_true", help="Prepare the Rust toolchain and target, then exit without building.")
    parser.add_argument("--skip-build", action="store_true", help="Package the existing build output.")
    parser.add_argument("--archive-only", choices=("windows-x64", "linux-x64", "macos-arm64"),
                        help="Archive an existing dist folder without rebuilding or changing its contents.")
    args = parser.parse_args()
    profile = "debug" if args.debug else "release"

    if args.archive_only:
        archive_package(distribution_dir(ROOT, profile) / args.archive_only, args.archive_only)
        return

    native_target, name, suffix = host_platform(platform.machine())
    target = args.target or native_target
    name, suffix = target_platform(target)
    if name == "windows-x64" and target != EOS_TARGET:
        raise SystemExit(f"Windows x64 EOS packages require {EOS_TARGET}")
    host_system = platform.system()
    system = "Windows" if name.startswith("windows-") else "Darwin" if name.startswith("macos-") else "Linux"
    if system == "Darwin" and host_system != "Darwin":
        raise SystemExit("macOS packaging requires Apple's SDK and signing tools; use the macOS workflow.")

    eos = target == EOS_TARGET

    # Separate target dir keeps packaging independent of the caller's cargo config.
    target_dir = ROOT / "target" / "package"
    if args.check_toolchain:
        prepare_build_toolchain(target, system)
        return
    if not args.skip_build:
        cargo = prepare_build_toolchain(target, system)
        env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir))
        if target.endswith("-windows-msvc"):
            # Avoid missing internal LLVM symbols when reusing incremental codegen
            # units on MSVC (rust-lang/rust#86049). Unchanged compiled dependencies
            # remain cached; ordinary developer cargo builds are unaffected.
            env["CARGO_INCREMENTAL"] = "0"
        command = [*cargo, "build", "--locked", "-p", "vi_game",
                   "--bin", BIN, "--target", target]
        if not args.debug:
            command.append("--release")
        try:
            subprocess.run(command, cwd=ROOT, env=env, check=True)
        except subprocess.CalledProcessError as error:
            return report_process_failure(error, f"Cargo build failed for {name} ({profile}); see the compiler error above")
    binary = target_dir / target / profile / f"{BIN}{suffix}"
    if not binary.is_file():
        raise SystemExit(f"Executable not found: {binary}")
    eos_runtime = binary.parent / EOS_DLL
    if eos and not eos_runtime.is_file():
        raise SystemExit(f"EOS runtime DLL not found: {eos_runtime}; rebuild the Windows package.")

    output = distribution_dir(ROOT, profile)
    package = output / name
    if package.resolve().parent != output.resolve() or not output.resolve().is_relative_to((ROOT / "dist").resolve()):
        raise SystemExit(f"Refusing to replace package outside versioned dist/: {package}")
    # Enumerate files explicitly so a previous launch's settings/logs cannot leak in.
    shutil.rmtree(package, ignore_errors=True)
    (package / "assets").mkdir(parents=True)
    executable = package / f"{BIN}{suffix}"
    shutil.copy2(binary, executable)
    executable.chmod(0o755)
    if eos:
        shutil.copy2(eos_runtime, package / EOS_DLL)
    if args.debug and system == "Windows":
        for pdb in {binary.with_suffix(".pdb"), binary.with_name(BIN.replace("-", "_") + ".pdb")}:
            if pdb.is_file():
                shutil.copy2(pdb, package / pdb.name)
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
    elif system == "Linux" and not args.debug:
        # DWARF from the release profile (debug = 1) is ~90% of the ELF. The symbol table stays,
        # so crash backtraces in logs/ still name functions.
        strip = args.strip_tool or ("strip" if host_system == "Linux" else f"{target.split('-')[0]}-linux-gnu-strip")
        if not shutil.which(strip):
            raise SystemExit(f"Linux strip tool not found: {strip}; configure --strip-tool or build in WSL.")
        subprocess.run([strip, "--strip-debug", str(executable)], check=True)

    archive_package(package, name)


def cli():
    try:
        return main()
    except subprocess.CalledProcessError as error:
        return report_process_failure(error, f"Packaging command failed: {error.cmd[0]}")
    except OSError as error:
        print(f"Packaging failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(cli())
