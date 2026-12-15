#!/usr/bin/env python3
"""Build every platform with one command into dist/vX.Y.Z/<platform>/.

Windows is built natively and Linux through Ubuntu WSL on Windows. Only macOS uses the
"Release builds" GitHub Actions workflow. The workflow builds the pushed commit, so push
before running. Requires the GitHub CLI (`gh`) logged in for macOS downloads. Archives and
their verified SHA-256 files are kept in dist/ alongside the unpacked folders.

    python scripts/build-all.py             # local host + the other platforms from CI
    python scripts/build-all.py --local     # Windows + WSL Linux on Windows
    python scripts/build-all.py --precompile-shaders  # Native Vulkan driver cache
"""
import argparse
import calendar
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

from distribution import distribution_dir


ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = "release.yml"
PLATFORMS = ("windows-x64", "linux-x64", "macos-arm64")


def run(*cmd, **kwargs):
    return subprocess.run(cmd, cwd=ROOT, check=True, text=True, **kwargs)


def capture(*cmd):
    return run(*cmd, stdout=subprocess.PIPE).stdout.strip()


def host_platform_name():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from package import host_platform
    return host_platform(platform.machine())[1]


def warn_uncommitted_changes(remote):
    if not remote or not capture("git", "status", "--porcelain", "--untracked-files=normal"):
        return
    print("Предупреждение: есть незакоммиченные изменения (включая новые файлы).")
    print("Локальные сборки используют текущее содержимое рабочей папки.")
    print("macOS через GitHub Actions использует только запушенный коммит; "
          "локальные изменения в него не попадут, поэтому результат будет отличаться "
          "от локальных сборок.")


def dispatch_and_wait(branch, sha):
    """Starts the workflow for `branch` and returns the id of the finished, successful run."""
    started = time.time()
    run("gh", "workflow", "run", WORKFLOW, "--ref", branch)
    run_id = None
    for _ in range(30):
        time.sleep(4)
        runs = json.loads(capture(
            "gh", "run", "list", "--workflow", WORKFLOW, "--branch", branch, "--limit", "5",
            "--json", "databaseId,headSha,createdAt,event",
        ))
        for item in runs:
            created = calendar.timegm(time.strptime(item["createdAt"], "%Y-%m-%dT%H:%M:%SZ"))
            if item["event"] == "workflow_dispatch" and item["headSha"] == sha and created >= started - 60:
                run_id = item["databaseId"]
                break
        if run_id:
            break
    if run_id is None:
        raise SystemExit("The dispatched workflow run did not appear")
    print(f"Waiting for workflow run {run_id} ...")
    run("gh", "run", "watch", str(run_id), "--exit-status")
    return run_id


def unpack(archive, dest):
    """Extracts a package archive (one top-level folder) into dest, replacing it."""
    if dest.resolve().parent != distribution_dir(ROOT).resolve() or dest.name not in PLATFORMS:
        raise SystemExit(f"Refusing to replace package outside dist/: {dest}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(tmp)
        else:
            with tarfile.open(archive) as tar:
                # Archives come from our own CI run; the data filter still refuses escapes.
                tar.extractall(tmp, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        (top,) = [p for p in tmp.iterdir() if p.is_dir()]
        shutil.rmtree(dest, ignore_errors=True)
        shutil.move(str(top), str(dest))


def retain_download(download, name):
    """Validates the downloaded checksum before retaining and unpacking the archive."""
    extension = ".zip" if name.startswith("windows-") else ".tar.gz"
    matches = list(download.rglob(f"voxel-industry-{name}{extension}"))
    if len(matches) != 1:
        raise SystemExit(f"Expected one archive for {name}, found {len(matches)}")
    archive = matches[0]
    checksum = archive.with_name(archive.name + ".sha256")
    expected, filename = checksum.read_text(encoding="ascii").strip().split(maxsplit=1)
    if filename != archive.name or hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Archive SHA-256 mismatch: {archive}")
    output = distribution_dir(ROOT)
    output.mkdir(parents=True, exist_ok=True)
    for path in (archive, checksum):
        shutil.copy2(path, output / path.name)
    unpack(output / archive.name, output / name)


def wsl_root(distro):
    """Checks the WSL toolchain before any slow builds or remote dispatch."""
    if not shutil.which("wsl"):
        raise SystemExit("Linux builds require WSL Ubuntu; use --platforms windows-x64 for Windows only.")
    prefix = ("wsl", "-d", distro, "--exec")
    path = capture(*prefix, "wslpath", "-a", str(ROOT))
    run("wsl", "-d", distro, "--cd", path, "--exec", "bash", "-lc",
        "command -v cargo && command -v python3 && command -v cc && command -v strip")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--local", action="store_true", help="Build locally available platforms only; no CI.")
    parser.add_argument("--platforms", help="Comma-separated platforms; on Windows defaults to all three.")
    parser.add_argument("--wsl-distro", default="Ubuntu", help="WSL distribution for Linux builds on Windows.")
    parser.add_argument("--linux-builder", choices=("wsl", "cross"), default="wsl",
                        help="Linux on Windows: WSL Ubuntu (default) or a configured native cross-toolchain.")
    parser.add_argument("--linux-strip-tool", help="Linux-compatible strip executable for --linux-builder cross.")
    parser.add_argument("--precompile-shaders", action="store_true",
                        help="Export the local native Vulkan driver cache into the package.")
    args = parser.parse_args()

    host = host_platform_name()
    available = [host] + (["linux-x64"] if host == "windows-x64" else [])
    defaults = available + (["macos-arm64"] if not args.local else [])
    requested = list(dict.fromkeys(args.platforms.split(",") if args.platforms else defaults))
    unknown = set(requested) - set(PLATFORMS)
    if unknown:
        raise SystemExit(f"Unsupported platforms: {', '.join(sorted(unknown))}")
    remote = [name for name in requested if name not in available]
    if any(name != "macos-arm64" for name in remote) or (remote and args.local):
        raise SystemExit(f"Cannot build {', '.join(remote)} locally on {host}; select --platforms explicitly.")
    warn_uncommitted_changes(remote)
    linux_path = wsl_root(args.wsl_distro) if (
        host == "windows-x64" and "linux-x64" in requested and args.linux_builder == "wsl"
    ) else None
    if remote:
        # Checked before the slow local build so a missing push fails at once.
        branch = capture("git", "rev-parse", "--abbrev-ref", "HEAD")
        sha = capture("git", "rev-parse", "HEAD")
        run("git", "fetch", "origin", branch)
        if capture("git", "rev-parse", f"origin/{branch}") != sha:
            raise SystemExit(f"Push {branch} first: CI builds the pushed commit, and HEAD is not on origin. "
                             "Use --local to build this OS only.")
    done = []
    for name in requested:
        if args.precompile_shaders and name != host:
            print(f"Shader cache export skipped for {name}: requires native target GPU and driver.", flush=True)
        if name == host:
            cmd = [sys.executable, str(ROOT / "scripts" / "package.py")]
            if args.precompile_shaders:
                cmd.append("--precompile-shaders")
            run(*cmd)
        elif name == "linux-x64" and linux_path:
            try:
                run("wsl", "-d", args.wsl_distro, "--cd", linux_path, "--exec",
                    "python3", "scripts/package.py")
            except subprocess.CalledProcessError as error:
                raise SystemExit(
                    f"Linux package build failed in WSL (exit code {error.returncode}). "
                    f"If ALSA development files are missing, run these in PowerShell, one at a time:\n"
                    f"  wsl -d {args.wsl_distro} -- sudo apt-get update\n"
                    f"  wsl -d {args.wsl_distro} -- sudo apt-get install -y pkg-config libasound2-dev"
                ) from None
        elif name == "linux-x64" and host == "windows-x64" and args.linux_builder == "cross":
            cmd = [sys.executable, str(ROOT / "scripts" / "package.py"), "--target", "x86_64-unknown-linux-gnu"]
            if args.linux_strip_tool:
                cmd += ["--strip-tool", args.linux_strip_tool]
            run(*cmd)
        else:
            continue
        done.append(name)
    if remote:
        run_id = dispatch_and_wait(branch, sha)
        for name in remote:
            with tempfile.TemporaryDirectory() as tmp:
                run("gh", "run", "download", str(run_id), "--name", f"voxel-industry-{name}", "--dir", tmp)
                retain_download(Path(tmp), name)
            done.append(name)

    output = distribution_dir(ROOT)
    print(f"\nBuilds in {output}:")
    for name in done:
        print(f"  {name}/  {', '.join(sorted(p.name for p in (output / name).iterdir()))}")


if __name__ == "__main__":
    sys.exit(main())
