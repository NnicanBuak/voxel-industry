#!/usr/bin/env python3
"""Build every platform with one command into dist/<platform>/.

The host platform is built locally. The others are built by the "Release builds" GitHub
Actions workflow (macOS and Linux cannot be built from Windows and vice versa): the script
dispatches it for the current branch, waits and unpacks the artifacts. The workflow builds
the pushed commit, so push before running. Requires the GitHub CLI (`gh`) logged in.

    python scripts/build-all.py             # local host + the other platforms from CI
    python scripts/build-all.py --local     # host platform only, no CI
"""
import argparse
import calendar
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
    shutil.rmtree(dest, ignore_errors=True)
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
        shutil.move(str(top), str(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--local", action="store_true", help="Build the host platform only.")
    args = parser.parse_args()

    host = host_platform_name()
    if not args.local:
        # Checked before the slow local build so a missing push fails at once.
        branch = capture("git", "rev-parse", "--abbrev-ref", "HEAD")
        sha = capture("git", "rev-parse", "HEAD")
        run("git", "fetch", "origin", branch)
        if capture("git", "rev-parse", f"origin/{branch}") != sha:
            raise SystemExit(f"Push {branch} first: CI builds the pushed commit, and HEAD is not on origin. "
                             "Use --local to build this OS only.")
        if capture("git", "status", "--porcelain", "--untracked-files=no"):
            print("Warning: uncommitted changes are not part of the CI builds.")
    run(sys.executable, str(ROOT / "scripts" / "package.py"))
    done = [host]
    if not args.local:
        run_id = dispatch_and_wait(branch, sha)
        for name in PLATFORMS:
            if name == host:
                continue
            with tempfile.TemporaryDirectory() as tmp:
                run("gh", "run", "download", str(run_id), "--name", f"voxel-industry-{name}", "--dir", tmp)
                (archive,) = [p for p in Path(tmp).iterdir() if p.suffix in (".zip", ".gz")]
                unpack(archive, ROOT / "dist" / name)
            done.append(name)

    print("\nBuilds in dist/:")
    for name in done:
        print(f"  {name}/  {', '.join(sorted(p.name for p in (ROOT / 'dist' / name).iterdir()))}")


if __name__ == "__main__":
    sys.exit(main())
