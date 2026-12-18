#!/usr/bin/env python3
"""Build a host package into dist/{release,debug}-vX.Y.Z/<platform>/.

The folder holds the executable, the default assets (also embedded in the executable, which
restores them on the first launch of a new build, then preserves edits until the next build).
Desktop builds include the matching EOS runtime beside the executable. Windows builds render
through Vulkan only; DirectX 12 is not supported, so no shader compiler DLLs ship. An archive of the folder is written next to it for
transfer and CI artifacts.
Build natively or with a configured cross-toolchain; macOS packaging requires macOS.
Use scripts/build-all.py for local builds or --release for all platform packages and publication.
"""
import argparse
import hashlib
import mmap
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
import eos_sdk


ROOT = Path(__file__).resolve().parent.parent
BIN = "voxel-industry"
PROFILE_FILE = "build-profile.txt"
EOS_DLL = "EOSSDK-Win64-Shipping.dll"
EOS_TARGET = "x86_64-pc-windows-msvc"
EOS_PACKAGES = {
    "windows-x64": EOS_DLL,
    "linux-x64": eos_sdk.RUNTIMES["x86_64-unknown-linux-gnu"],
    "linux-arm64": eos_sdk.RUNTIMES["aarch64-unknown-linux-gnu"],
    "macos-x64": eos_sdk.RUNTIMES["x86_64-apple-darwin"],
    "macos-arm64": eos_sdk.RUNTIMES["aarch64-apple-darwin"],
}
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


def verify_executable_eos(executable, name):
    """Catch stale offline or wrongly linked executables (including --skip-build)."""
    library = EOS_PACKAGES[name]
    if name.startswith("macos-"):
        required = (f"@rpath/{library}", "@loader_path")
    elif name.startswith("linux-"):
        required = (library, "$ORIGIN")
    else:
        required = (library,)
    with executable.open("rb") as source:
        if not executable.stat().st_size:
            raise SystemExit(f"Empty executable: {executable}")
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
            # Dynamic dependency and rpath names are NUL-terminated strings.
            if any(data.find(value.encode("ascii") + b"\0") < 0 for value in required):
                raise SystemExit(f"Executable lacks EOS runtime linkage or local loader path: {executable}")


def archive_package(package, name, profile=None):
    """Archives an existing package, including Unix executable permissions on Windows hosts."""
    output = package.parent
    files = sorted(path for path in package.rglob("*") if path.is_file())
    executable = package / (BIN + (".exe" if name.startswith("windows-") else ""))
    if not executable.is_file():
        raise SystemExit(f"Executable not found: {executable}")
    runtime = EOS_PACKAGES.get(name)
    if runtime is None:
        raise SystemExit(f"Unsupported EOS distribution: {name}")
    if not (package / runtime).is_file():
        raise SystemExit(f"EOS runtime not found: {package / runtime}")
    if sha256_file(package / runtime) != eos_sdk.RUNTIME_SHA256[runtime]:
        raise SystemExit(f"EOS runtime SHA-256 mismatch: {package / runtime}")
    if not (package / eos_sdk.NOTICE).is_file():
        raise SystemExit(f"EOS third-party notice missing: {package / eos_sdk.NOTICE}")
    verify_executable_eos(executable, name)
    if profile is not None:
        marker = package / PROFILE_FILE
        if not marker.is_file() or marker.read_bytes() != (profile + "\n").encode("ascii"):
            raise SystemExit(f"Package profile mismatch: expected {profile} in {marker}; rebuild the package.")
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


def verify_archive_eos(archive, name, profile=None):
    """Reject an offline, wrong-profile or incorrect remote package before retaining it."""
    runtime = EOS_PACKAGES[name]
    top = f"{BIN}-{name}"
    actual_profile = None
    try:
        if name.startswith("windows-"):
            with zipfile.ZipFile(archive) as source:
                with source.open(f"{top}/{runtime}") as library:
                    digest = hashlib.file_digest(library, "sha256").hexdigest()
                source.getinfo(f"{top}/{eos_sdk.NOTICE}")
                if profile is not None:
                    with source.open(f"{top}/{PROFILE_FILE}") as marker:
                        actual_profile = marker.read(32)
        else:
            with tarfile.open(archive, "r:gz") as source:
                for file in (runtime, eos_sdk.NOTICE):
                    member = source.getmember(f"{top}/{file}")
                    if not member.isfile():
                        raise ValueError(f"{file} is not a regular file")
                with source.extractfile(f"{top}/{runtime}") as library:
                    digest = hashlib.file_digest(library, "sha256").hexdigest()
                if profile is not None:
                    member = source.getmember(f"{top}/{PROFILE_FILE}")
                    if not member.isfile():
                        raise ValueError(f"{PROFILE_FILE} is not a regular file")
                    with source.extractfile(member) as marker:
                        actual_profile = marker.read(32)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, tarfile.TarError) as error:
        raise SystemExit(f"EOS package incomplete: {archive}: {error}") from None
    if digest != eos_sdk.RUNTIME_SHA256[runtime]:
        raise SystemExit(f"EOS runtime SHA-256 mismatch in {archive}")
    if profile is not None and actual_profile != (profile + "\n").encode("ascii"):
        raise SystemExit(f"Package profile mismatch in {archive}: expected {profile}.")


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
    parser.add_argument("--prepare-eos", action="store_true", help="Install or validate the pinned EOS SDK without compiling.")
    parser.add_argument("--require-eos-credentials", action="store_true", help="Fail if the complete game-client configuration is not available.")
    parser.add_argument("--archive-only", choices=tuple(EOS_PACKAGES),
                        help="Archive an existing dist folder without rebuilding or changing its contents.")
    args = parser.parse_args()
    profile = "debug" if args.debug else "release"

    if args.archive_only:
        archive_package(distribution_dir(ROOT, profile) / args.archive_only, args.archive_only, profile)
        return

    native_target, name, suffix = host_platform(platform.machine())
    target = args.target or native_target
    name, suffix = target_platform(target)
    if target not in eos_sdk.RUNTIMES:
        raise SystemExit(f"EOS distribution is not supported for {target}")
    host_system = platform.system()
    system = "Windows" if name.startswith("windows-") else "Darwin" if name.startswith("macos-") else "Linux"
    if system == "Darwin" and host_system != "Darwin":
        raise SystemExit("macOS packaging requires Apple's SDK and signing tools; use the macOS workflow.")

    if args.require_eos_credentials:
        eos_sdk.require_credentials()
    runtime = eos_sdk.RUNTIMES[target]
    if args.prepare_eos:
        eos_sdk.notice_path(eos_sdk.resolve_sdk(ROOT, target))
        return

    # Separate target dir keeps packaging independent of the caller's cargo config.
    target_dir = ROOT / "target" / "package"
    if args.check_toolchain:
        prepare_build_toolchain(target, system)
        return
    if not args.skip_build:
        cargo = prepare_build_toolchain(target, system)
        sdk = eos_sdk.resolve_sdk(ROOT, target)
        eos_sdk.notice_path(sdk)
        if not args.require_eos_credentials and any(not os.environ.get(name, "").strip() for name in eos_sdk.CREDENTIALS):
            print("EOS will be linked; set all five VI_EOS_* game-client credentials at runtime if not embedded.", flush=True)
        env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir),
                   VI_EOS_SDK=str(sdk), VI_EOS_OFFLINE="0")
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
    eos_runtime = binary.parent / runtime
    marker = binary.parent / "vi-eos-runtime.txt"
    if not eos_runtime.is_file() or not marker.is_file() or marker.read_text() != runtime:
        raise SystemExit(f"EOS-enabled build not found for {target}; rebuild the package without VI_EOS_OFFLINE.")
    if sha256_file(eos_runtime) != eos_sdk.RUNTIME_SHA256[runtime]:
        raise SystemExit(f"EOS runtime {runtime} does not match the pinned SDK; rebuild the package.")
    sdk = eos_sdk.resolve_sdk(ROOT, target) if args.skip_build else sdk
    verify_executable_eos(binary, name)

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
    shutil.copy2(eos_runtime, package / runtime)
    shutil.copy2(eos_sdk.notice_path(sdk), package / eos_sdk.NOTICE)
    if args.debug and system == "Darwin":
        # Cargo may produce a separate dSYM bundle on macOS. Preserve it when
        # present, rather than silently losing symbolic backtraces in tests.
        dsym = binary.with_name(binary.name + ".dSYM")
        if dsym.is_dir():
            shutil.copytree(dsym, package / dsym.name)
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
        # Keep Epic's signed universal dylib unmodified. Its install name is
        # @rpath/libEOSSDK-Mac-Shipping.dylib; Cargo embeds @loader_path.
        dylib = package / runtime
        dylib_arch = subprocess.check_output(["lipo", "-archs", str(dylib)], text=True).split()
        if expected not in dylib_arch:
            raise SystemExit(f"EOS dylib does not support {expected}: {dylib_arch}")
        subprocess.run(["codesign", "--verify", "--strict", str(dylib)], check=True)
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

    (package / PROFILE_FILE).write_bytes((profile + "\n").encode("ascii"))
    archive_package(package, name, profile)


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
