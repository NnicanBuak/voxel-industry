#!/usr/bin/env python3
"""Build local distributions, or publish a complete versioned release.

Default builds never contact GitHub Actions. Windows builds natively and Linux
through Ubuntu WSL by default. Release mode requires a clean, pushed Windows x64
checkout and an authenticated GitHub CLI. It builds Windows and Linux locally,
dispatches the macOS ARM64 workflow once, then publishes all three archives and
checksums together as a GitHub Release tagged with the Cargo workspace version.

    python scripts/build-all.py            # Windows + WSL Linux, no CI
    python scripts/build-all.py --debug    # local debug packages, no CI
    python scripts/build-all.py --platforms linux-x64
    python scripts/build-all.py --debug --platforms macos-arm64  # explicit Mac CI debug package; no release
    python scripts/build-all.py --release  # all platforms + GitHub Release
    python scripts/build-all.py --debug --drive-folder FOLDER_URL  # upload archives
    python scripts/build-all.py --debug --upload-only --drive-folder FOLDER_URL  # retry
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
import zipfile
from urllib.parse import urlparse

from distribution import distribution_dir, release_tag, process_exit_status, report_process_failure
import eos_sdk


ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = "release.yml"
PLATFORMS = ("windows-x64", "linux-x64", "macos-arm64")
LOCAL_PLATFORMS = (*PLATFORMS, "linux-arm64", "macos-x64")


def run(*cmd, **kwargs):
    return subprocess.run(cmd, cwd=ROOT, check=True, text=True, **kwargs)


def run_package(*cmd):
    # package.py streams the compiler diagnostic and reports the failing stage.
    # Do not wrap that already-reported failure in another Python exception trace.
    try:
        run(*cmd)
    except subprocess.CalledProcessError as error:
        raise SystemExit(process_exit_status(error)) from None


def capture(*cmd):
    return run(*cmd, stdout=subprocess.PIPE).stdout.strip()


def host_platform_name():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from package import host_platform
    return host_platform(platform.machine())[1]


def release_repository():
    """Publish to the same GitHub repository that will supply the CI commit."""
    origin = capture("git", "remote", "get-url", "origin")
    match = re.fullmatch(r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?", origin)
    if not match:
        raise SystemExit("Release mode requires a GitHub origin remote.")
    return match.group(1)


def require_new_release(repo, tag):
    """Fail closed on API errors; include drafts and all pages of Releases."""
    tags = capture("gh", "api", f"repos/{repo}/releases?per_page=100",
                   "--paginate", "--jq", ".[].tag_name").splitlines()
    if tag in tags or tag.removeprefix("v") in tags:
        raise SystemExit(f"Release {tag} already exists. Increment workspace.package.version in Cargo.toml before building.")


def checked_existing_tag(tag, sha):
    """A pre-existing tag is safe only when it already identifies this commit."""
    ref = f"refs/tags/{tag}"
    rows = capture("git", "ls-remote", "--tags", "origin", ref, f"{ref}^{{}}").splitlines()
    refs = {name: commit for commit, name in (line.split() for line in rows)}
    if not refs:
        return False
    if refs.get(f"{ref}^{{}}", refs.get(ref)) != sha:
        raise SystemExit(f"Tag {tag} already points to a different commit; choose a new Cargo version.")
    return True


def require_release_checkout(sha):
    if capture("git", "status", "--porcelain", "--untracked-files=normal"):
        raise SystemExit("Release mode requires a clean working tree. Commit and push your changes first.")
    if capture("git", "rev-parse", "HEAD") != sha:
        raise SystemExit("HEAD changed during the release build; aborting to avoid mixed platform revisions.")


def require_pushed_revision(branch, sha):
    run("git", "fetch", "--no-tags", "origin", branch)
    if capture("git", "rev-parse", "FETCH_HEAD") != sha:
        raise SystemExit(f"Push/update {branch} first: CI must build the same revision as the local packages.")


def prepare_release():
    """All release identity and duplicate-version checks precede any build."""
    if not shutil.which("gh"):
        raise SystemExit("Release mode requires GitHub CLI (gh) with gh auth login.")
    repo = release_repository()
    tag = release_tag(ROOT)
    require_new_release(repo, tag)
    branch = capture("git", "rev-parse", "--abbrev-ref", "HEAD")
    if branch == "HEAD":
        raise SystemExit("Release mode requires a pushed branch, not detached HEAD.")
    sha = capture("git", "rev-parse", "HEAD")
    require_release_checkout(sha)
    checked_existing_tag(tag, sha)
    require_pushed_revision(branch, sha)
    require_release_eos(repo)
    return repo, branch, sha, tag


def require_release_eos(repo):
    eos_sdk.require_credentials()
    require_ci_eos(repo)


def require_ci_eos(repo):
    secret_names = {entry["name"] for entry in json.loads(
        capture("gh", "secret", "list", "--repo", repo, "--json", "name"))}
    missing = set(eos_sdk.CREDENTIALS) - secret_names
    if missing:
        raise SystemExit("Set the matching restricted EOS game-client GitHub Actions secrets before remote packaging: "
                         + ", ".join(sorted(missing)))


def prepare_remote_debug():
    """Debug artifacts are not GitHub releases and may reuse an existing version."""
    if not shutil.which("gh"):
        raise SystemExit("Remote macOS debug packaging requires GitHub CLI (gh) with gh auth login.")
    repo = release_repository()
    branch = capture("git", "rev-parse", "--abbrev-ref", "HEAD")
    if branch == "HEAD":
        raise SystemExit("Remote macOS debug packaging requires a pushed branch, not detached HEAD.")
    sha = capture("git", "rev-parse", "HEAD")
    require_release_checkout(sha)
    require_pushed_revision(branch, sha)
    require_ci_eos(repo)
    return repo, branch, sha, release_tag(ROOT)


def dispatch_and_wait(repo, branch, sha, tag, profile="release"):
    """Match this profile and invocation, not an earlier or concurrent run."""
    if profile not in ("debug", "release"):
        raise SystemExit(f"Unsupported macOS package profile: {profile}")
    request_id = uuid.uuid4().hex
    title = f"macOS {profile} package {tag} ({request_id})"
    run("gh", "workflow", "run", WORKFLOW, "--repo", repo, "--ref", branch,
        "-f", f"release_tag={tag}", "-f", f"expected_sha={sha}", "-f", f"request_id={request_id}",
        "-f", f"profile={profile}")
    run_id = None
    for _ in range(30):
        time.sleep(4)
        runs = json.loads(capture(
            "gh", "run", "list", "--repo", repo, "--workflow", WORKFLOW, "--branch", branch, "--limit", "30",
            "--json", "databaseId,headSha,displayTitle,event",
        ))
        for item in runs:
            if item["event"] == "workflow_dispatch" and item["displayTitle"] == title:
                if item["headSha"] != sha:
                    raise SystemExit("The remote branch changed before dispatch; macOS revision does not match local packages.")
                run_id = item["databaseId"]
                break
        if run_id is not None:
            break
    if run_id is None:
        raise SystemExit("The dispatched macOS package workflow run did not appear; check GitHub Actions before retrying.")
    print(f"Waiting for workflow run {run_id} ...", flush=True)
    run("gh", "run", "watch", str(run_id), "--repo", repo, "--exit-status")
    return run_id


def package_archive(output, name):
    extension = ".zip" if name.startswith("windows-") else ".tar.gz"
    return output / f"voxel-industry-{name}{extension}"


def verified_archive(archive):
    checksum = archive.with_name(archive.name + ".sha256")
    try:
        expected, filename = checksum.read_text(encoding="ascii").strip().split(maxsplit=1)
        with archive.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Missing or invalid package/checksum: {archive}: {error}") from None
    if filename != archive.name or actual != expected:
        raise SystemExit(f"Archive SHA-256 mismatch: {archive}")
    return archive, checksum


def verified_profile_archive(archive, name, profile):
    files = verified_archive(archive)
    from package import verify_archive_eos
    verify_archive_eos(archive, name, profile)
    return files


def drive_folder_id(value):
    """Accept only a Google Drive folder URL or its opaque folder ID."""
    value = value.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]+", value):
        return value
    try:
        parsed = urlparse(value)
    except ValueError:
        raise SystemExit("Invalid Google Drive folder URL.") from None
    if parsed.scheme == "https" and parsed.netloc == "drive.google.com":
        match = re.fullmatch(r"/drive/(?:u/[0-9]+/)?folders/([A-Za-z0-9_-]+)/?", parsed.path)
        if match:
            return match.group(1)
    raise SystemExit("Use a Google Drive parent folder URL (drive.google.com/drive/folders/...) or a folder ID.")


def drive_settings_path():
    return ROOT / ".build-all.local.json"


def load_drive_settings():
    try:
        settings = json.loads(drive_settings_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (ValueError, UnicodeError):
        raise SystemExit("Invalid saved Drive settings; use --drive-folder to replace them or --forget-drive-folder to clear them.") from None
    if not isinstance(settings, dict) or not isinstance(settings.get("folder"), str) or not isinstance(settings.get("remote"), str):
        raise SystemExit("Invalid saved Drive settings; use --drive-folder to replace them or --forget-drive-folder to clear them.")
    return settings


def save_drive_settings(folder, remote):
    path = drive_settings_path()
    payload = json.dumps({"folder": str(folder), "remote": remote}, ensure_ascii=False, indent=2) + "\n"
    try:
        if path.read_text(encoding="utf-8") == payload:
            return
    except (FileNotFoundError, UnicodeError):
        pass
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=ROOT,
                                     prefix=".build-all.local.", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
        file.write(payload)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def choose_drive_folder(args):
    if args.no_drive:
        return None
    value = args.drive_folder
    interactive = value is None and sys.stdin.isatty()
    if interactive:
        try:
            answer = input("Save builds to Google Drive? (y/N): ")
        except EOFError:
            return None
        if answer.strip().lower() not in ("y", "yes"):
            return None

    saved = load_drive_settings() if value is None else {}
    default_folder = saved.get("folder")
    if interactive:
        hint = "Enter to use the last saved destination" if default_folder else "Enter to skip"
        try:
            value = input(f"Google Drive parent folder URL, ID or synced folder path ({hint}): ").strip()
        except EOFError:
            return None
        value = value or default_folder
    elif value is None and default_folder:
        value = default_folder
        print("Using saved Google Drive destination. Use --drive-folder to change it or --no-drive to skip.")
    args.drive_remote = getattr(args, "drive_remote", None) or saved.get("remote") or "vi-drive"
    if not value or not value.strip():
        return None
    value = value.strip()
    # Explorer's Copy as path includes quotes; accept that form at the prompt.
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        value = value[1:-1]
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return drive_folder_id(value)


def prepare_drive(folder_id, remote):
    """Check the selected remote and folder before spending time building."""
    if isinstance(folder_id, Path):
        if not folder_id.is_dir():
            raise SystemExit(f"Synced Google Drive folder does not exist: {folder_id}")
        return folder_id
    if not shutil.which("rclone"):
        raise SystemExit("Google Drive upload requires rclone (https://rclone.org/downloads/). "
                         "Install it, run rclone config, or use --no-drive.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", remote):
        raise SystemExit("--drive-remote must be a configured rclone remote name without a colon or path.")
    remotes = capture("rclone", "listremotes", "--long").splitlines()
    if not any(row.split() == [remote + ":", "drive"] for row in remotes):
        raise SystemExit(f"Configure a Google Drive rclone remote named {remote!r} with write access using rclone config.")
    # Resolve the selected folder with the authenticated Google account; do not
    # print unrelated folder contents or read rclone's credential configuration.
    capture("rclone", "lsf", remote + ":", "--drive-root-folder-id", folder_id, "--max-depth", "1")
    return (remote, folder_id)


def copy_to_synced_folder(source, target):
    """Verify a staged copy before replacing the selected package filename."""
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").digest()

    expected = digest(source)
    if target.is_file() and target.stat().st_size == source.stat().st_size and digest(target) == expected:
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".vi-upload-", suffix=".tmp",
                                     delete=False) as staging:
        temporary = Path(staging.name)
    try:
        shutil.copyfile(source, temporary)
        if digest(temporary) != expected:
            raise OSError(f"Copied package checksum mismatch: {source}")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def upload_drive(destination, output, names, profile, folder_name=None):
    """Publish the exact completed packages and checksums, never dist wholesale."""
    # Validate every local checksum, but only distribute the archives on Drive.
    assets = [verified_profile_archive(package_archive(output, name), name, profile)[0]
              for name in names]
    folder_name = folder_name or output.name
    try:
        if isinstance(destination, Path):
            # Drive for desktop handles authentication and background sync.
            # Do not recreate a missing mount or parent path on another disk.
            target = destination / folder_name
            target.mkdir(exist_ok=True)
            for path in assets:
                copy_to_synced_folder(path, target / path.name)
        else:
            remote, folder_id = destination
            target = f"{remote}:{folder_name}"
            # Only replace selected files; rclone verifies Drive's checksum.
            for path in assets:
                run("rclone", "copyto", str(path), f"{target}/{path.name}",
                    "--drive-root-folder-id", folder_id, "--checksum", "--progress")
    except (subprocess.CalledProcessError, OSError):
        retry = "python scripts/build-all.py --upload-only"
        if profile == "debug":
            retry += " --debug"
        retry += " --platforms " + ",".join(names)
        print(f"Google Drive upload failed; local verified archives remain in {output}. "
              f"Retry the upload without rebuilding: {retry}", file=sys.stderr)
        raise
    if isinstance(destination, Path):
        print(f"Copied to synced folder: {target} ({len(assets)} files). "
              "Check Google Drive for desktop for cloud sync completion.")
    else:
        print(f"Google Drive upload complete: {folder_name} ({len(assets)} files)")


def publish_release(repo, tag, sha):
    """Publish one release containing every verified platform package."""
    output = distribution_dir(ROOT)
    if release_tag(ROOT) != tag:
        raise SystemExit("Cargo version changed during release build.")
    assets = [file for name in PLATFORMS
              for file in verified_profile_archive(package_archive(output, name), name, "release")]
    require_release_checkout(sha)
    require_new_release(repo, tag)
    if not checked_existing_tag(tag, sha):
        # Create the tag only after every platform package has been built and verified.
        # The API will reject a competing tag rather than overwrite it.
        run("gh", "api", "--method", "POST", f"repos/{repo}/git/refs",
            "-f", f"ref=refs/tags/{tag}", "-f", f"sha={sha}")
    # gh creates a draft while uploading assets, then publishes it; never clobber an existing release.
    run("gh", "release", "create", tag, *map(str, assets), "--repo", repo,
        "--verify-tag", "--title", tag, "--generate-notes")
    published = json.loads(capture("gh", "release", "view", tag, "--repo", repo,
                                   "--json", "tagName,isDraft,assets,url"))
    names = {asset["name"] for asset in published["assets"]}
    if published["tagName"] != tag or published["isDraft"] or names != {file.name for file in assets}:
        raise SystemExit(f"Release verification failed for {tag}; inspect GitHub before retrying.")
    print(f"Release {tag} published: {published['url']}")


def unpack(archive, dest, profile="release"):
    """Extracts a package archive (one top-level folder) into dest, replacing it."""
    if dest.resolve().parent != distribution_dir(ROOT, profile).resolve() or dest.name not in PLATFORMS:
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


def retain_download(download, name, profile="release"):
    """Validates the downloaded checksum before retaining and unpacking the archive."""
    matches = list(download.rglob(package_archive(Path("."), name).name))
    if len(matches) != 1:
        raise SystemExit(f"Expected one archive for {name}, found {len(matches)}")
    archive = matches[0]
    archive, checksum = verified_profile_archive(archive, name, profile)
    output = distribution_dir(ROOT, profile)
    output.mkdir(parents=True, exist_ok=True)
    for path in (archive, checksum):
        shutil.copy2(path, output / path.name)
    unpack(output / archive.name, output / name, profile)


def propagate_wsl_eos_environment():
    # WSL only inherits explicitly listed variables from Windows. Do not copy
    # credentials into command arguments, workflow inputs, or temporary files.
    selected = {name: name for name in eos_sdk.CREDENTIALS if name in os.environ}
    for path_var in ("VI_EOS_SDK", "VI_EOS_SDK_ARCHIVE"):
        if os.environ.get(path_var):
            selected[path_var] = path_var + "/p"
    entries = [part for part in os.environ.get("WSLENV", "").split(":")
               if part and part.split("/")[0] not in selected]
    entries.extend(selected.values())
    os.environ["WSLENV"] = ":".join(part for part in entries if part)


def wsl_root(distro):
    """Checks the WSL toolchain before any slow builds or remote dispatch."""
    if not shutil.which("wsl"):
        raise SystemExit("Linux builds require WSL Ubuntu; use --platforms windows-x64 for Windows only.")
    propagate_wsl_eos_environment()
    prefix = ("wsl", "-d", distro, "--exec")
    path = capture(*prefix, "wslpath", "-a", str(ROOT))
    run("wsl", "-d", distro, "--cd", path, "--exec", "bash", "-lc",
        "command -v python3 && command -v cc && command -v strip")
    run("wsl", "-d", distro, "--cd", path, "--exec",
        "python3", "scripts/package.py", "--check-toolchain")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--release", action="store_true", help="Build all three platforms and publish a new GitHub Release.")
    mode.add_argument("--local", action="store_true", help="Explicitly prohibit CI dispatch.")
    mode.add_argument("--upload-only", action="store_true", help="Upload existing verified archives for the current version without building or dispatching CI.")
    parser.add_argument("--debug", action="store_true", help="Build debug packages instead of release packages; explicitly select macos-arm64 for remote Mac debug packaging.")
    parser.add_argument("--platforms", help="Comma-separated platforms; on Windows defaults to Windows and Linux. Remote macos-arm64 requires explicit --debug or --release.")
    parser.add_argument("--wsl-distro", default="Ubuntu", help="WSL distribution for Linux builds on Windows.")
    parser.add_argument("--linux-builder", choices=("wsl", "cross"), default="wsl",
                        help="Linux on Windows: WSL Ubuntu (default) or a configured native cross-toolchain.")
    parser.add_argument("--linux-strip-tool", help="Linux-compatible strip executable for --linux-builder cross.")
    drive = parser.add_mutually_exclusive_group()
    drive.add_argument("--drive-folder", help="Google Drive parent folder URL, ID or absolute synced path. Skip prompts and remember after validation.")
    drive.add_argument("--no-drive", action="store_true", help="Skip the Google Drive prompt and upload.")
    drive.add_argument("--forget-drive-folder", action="store_true", help="Clear the saved local Drive destination and exit without building.")
    parser.add_argument("--drive-remote", help="Authenticated rclone Google Drive remote name (default: saved remote or vi-drive).")
    args = parser.parse_args()
    if args.forget_drive_folder:
        drive_settings_path().unlink(missing_ok=True)
        print("Saved Google Drive destination cleared.")
        return
    if args.debug and args.release:
        parser.error("--debug cannot be combined with --release.")
    profile = "debug" if args.debug else "release"
    profile_args = ["--debug"] if args.debug else []

    folder_id = choose_drive_folder(args)
    if args.upload_only:
        if not folder_id:
            parser.error("--upload-only requires a Google Drive folder.")
        output = distribution_dir(ROOT, profile)
        legacy = ROOT / "dist" / f"{profile}-{release_tag(ROOT)}"
        folder_name = output.name
        if not output.exists() and legacy.is_dir():
            output = legacy
        requested = (list(dict.fromkeys(args.platforms.split(","))) if args.platforms else
                     [name for name in LOCAL_PLATFORMS if package_archive(output, name).is_file()])
        if not requested or set(requested) - set(LOCAL_PLATFORMS):
            raise SystemExit("No matching package platforms for upload; select existing archives with --platforms.")
        destination = prepare_drive(folder_id, args.drive_remote)
        save_drive_settings(folder_id, args.drive_remote)
        if output.name != folder_name:
            upload_drive(destination, output, requested, profile, folder_name=folder_name)
        else:
            upload_drive(destination, output, requested, profile)
        return

    host = host_platform_name()
    available = [host] + (["linux-x64"] if host == "windows-x64" else [])
    if args.release:
        if args.platforms:
            parser.error("--release always builds all three platforms; do not specify --platforms.")
        if host != "windows-x64":
            raise SystemExit("--release requires a Windows x64 host to build Windows and Linux locally, plus macOS in CI.")
        # Check the version and authenticated repository before WSL setup or any slow build.
        repo, branch, sha, tag = prepare_release()
        requested = list(PLATFORMS)
    else:
        requested = list(dict.fromkeys(args.platforms.split(",") if args.platforms else available))
    unknown = set(requested) - set(LOCAL_PLATFORMS)
    if unknown:
        raise SystemExit(f"Unsupported platforms: {', '.join(sorted(unknown))}")
    remote = [name for name in requested if name not in available]
    remote_debug = bool(remote and args.debug and args.platforms and not args.local and remote == ["macos-arm64"])
    if remote and not args.release and not remote_debug:
        raise SystemExit(f"Cannot build {', '.join(remote)} locally on {host}; use --debug --platforms macos-arm64 "
                         "for an explicit remote debug artifact or --release on Windows to publish all platforms.")
    if remote_debug:
        repo, branch, sha, tag = prepare_remote_debug()
    destination = prepare_drive(folder_id, args.drive_remote) if folder_id else None
    if destination:
        save_drive_settings(folder_id, args.drive_remote)
    linux_path = wsl_root(args.wsl_distro) if (
        host == "windows-x64" and "linux-x64" in requested and args.linux_builder == "wsl"
    ) else None
    done = []
    if args.release:
        profile_args.append("--require-eos-credentials")
    for name in requested:
        if name == host:
            run_package(sys.executable, str(ROOT / "scripts" / "package.py"), *profile_args)
        elif name == "linux-x64" and linux_path:
            run_package("wsl", "-d", args.wsl_distro, "--cd", linux_path, "--exec",
                        "python3", "scripts/package.py", *profile_args)
        elif name == "linux-x64" and host == "windows-x64" and args.linux_builder == "cross":
            cmd = [sys.executable, str(ROOT / "scripts" / "package.py"), "--target", "x86_64-unknown-linux-gnu", *profile_args]
            if args.linux_strip_tool:
                cmd += ["--strip-tool", args.linux_strip_tool]
            run_package(*cmd)
        else:
            continue
        done.append(name)
    if args.release:
        # Do not consume any remote minutes if a local archive or checksum is missing or stale.
        output = distribution_dir(ROOT)
        if release_tag(ROOT) != tag or set(done) != set(PLATFORMS[:2]):
            raise SystemExit("Local packages or Cargo version do not match the release request.")
        for name in done:
            verified_profile_archive(package_archive(output, name), name, profile)
        # A concurrent release or source change must not consume paid macOS minutes.
        require_release_checkout(sha)
        require_new_release(repo, tag)
        checked_existing_tag(tag, sha)
        require_pushed_revision(branch, sha)
    if remote_debug:
        # Never dispatch a debug job if local packages are missing or HEAD changed.
        if release_tag(ROOT) != tag or set(done) != set(requested) - set(remote):
            raise SystemExit("Local packages or Cargo version do not match the debug request.")
        for name in done:
            verified_profile_archive(package_archive(distribution_dir(ROOT, profile), name), name, profile)
        require_release_checkout(sha)
        require_pushed_revision(branch, sha)
    if remote:
        run_id = dispatch_and_wait(repo, branch, sha, tag, profile)
        for name in remote:
            with tempfile.TemporaryDirectory() as tmp:
                run("gh", "run", "download", str(run_id), "--repo", repo,
                    "--name", f"voxel-industry-{name}-{profile}", "--dir", tmp)
                retain_download(Path(tmp), name, profile)
            done.append(name)
    if args.release:
        if set(done) != set(PLATFORMS):
            raise SystemExit("Not all platform packages were built; release not published.")
        publish_release(repo, tag, sha)

    output = distribution_dir(ROOT, profile)
    print(f"\nBuilds in {output}:")
    for name in done:
        print(f"  {name}/  {', '.join(sorted(p.name for p in (output / name).iterdir()))}")
    if destination:
        upload_drive(destination, output, done, profile)


def cli():
    try:
        return main()
    except subprocess.CalledProcessError as error:
        return report_process_failure(error, f"Build command failed: {error.cmd[0]}")
    except OSError as error:
        print(f"Build failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(cli())
