#!/usr/bin/env python3
"""Build every platform with one command into dist/<platform>/.

Windows is built natively and Linux through Ubuntu WSL on Windows. Only macOS uses the
"Release builds" GitHub Actions workflow. The workflow builds the pushed commit, so push
before running. Requires the GitHub CLI (`gh`) logged in for macOS downloads. Archives and
their verified SHA-256 files are kept in dist/ alongside the unpacked folders.

    python scripts/build-all.py             # local host + the other platforms from CI
    python scripts/build-all.py --local     # local builds only (Windows + WSL Linux on Windows)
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
    if dest.resolve().parent != (ROOT / "dist").resolve() or dest.name not in PLATFORMS:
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
    archive = download / f"voxel-industry-{name}{extension}"
    checksum = archive.with_name(archive.name + ".sha256")
    expected, filename = checksum.read_text(encoding="ascii").strip().split(maxsplit=1)
    if filename != archive.name or hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Archive SHA-256 mismatch: {archive}")
    output = ROOT / "dist"
    output.mkdir(exist_ok=True)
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
        if capture("git", "status", "--porcelain", "--untracked-files=no"):
            print("Warning: uncommitted changes are not part of the CI builds.")
    done = []
    for name in requested:
        if name == host:
            run(sys.executable, str(ROOT / "scripts" / "package.py"))
        elif name == "linux-x64" and linux_path:
            run("wsl", "-d", args.wsl_distro, "--cd", linux_path, "--exec",
                "python3", "scripts/package.py")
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

    print("\nBuilds in dist/:")
    for name in done:
        print(f"  {name}/  {', '.join(sorted(p.name for p in (ROOT / 'dist' / name).iterdir()))}")


if __name__ == "__main__":
    sys.exit(main())
