"""Resolve a pinned official desktop EOS C SDK without putting the SDK in Git."""
import hashlib
import http.client
import http.cookiejar
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

VERSION = "1.20.1.3"
URL = "https://onlineservices.epicgames.com/api/cosmos/sdk/download?archive_id=969&archive_type=sdk"
ARCHIVE_SIZE = 552856322
ARCHIVE_SHA256 = "5f9a3ca3614ea574debf7fa6f150ec38b48a899d91450d6c757c7b51137f2f5b"
RUNTIMES = {
    "x86_64-pc-windows-msvc": "EOSSDK-Win64-Shipping.dll",
    "x86_64-unknown-linux-gnu": "libEOSSDK-Linux-Shipping.so",
    "aarch64-unknown-linux-gnu": "libEOSSDK-LinuxArm64-Shipping.so",
    "x86_64-apple-darwin": "libEOSSDK-Mac-Shipping.dylib",
    "aarch64-apple-darwin": "libEOSSDK-Mac-Shipping.dylib",
}
RUNTIME_SHA256 = {
    "EOSSDK-Win64-Shipping.dll": "8388bf14d862eac527263d76a5fb144062622b3c38b6043286ccb7767ed6aaf9",
    "libEOSSDK-Linux-Shipping.so": "7e499189a490e7ed39f13cd752a95642ea7ef56da037d326e12eb26d39ac20ae",
    "libEOSSDK-LinuxArm64-Shipping.so": "a796d0ed0f4bcf000cb3c3d44c41759ac818a15c03db1424c239175d002de211",
    "libEOSSDK-Mac-Shipping.dylib": "9947d64bfb28ee49c946d3be676b86b45c24cdb47d0ad1617eae37963555eadf",
}
IMPORT_LIB = "EOSSDK-Win64-Shipping.lib"
NOTICE = "ThirdPartySoftwareNotice.txt"
CREDENTIALS = ("VI_EOS_PRODUCT_ID", "VI_EOS_SANDBOX_ID", "VI_EOS_DEPLOYMENT_ID",
               "VI_EOS_CLIENT_ID", "VI_EOS_CLIENT_SECRET")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def sdk_problem(sdk, target):
    """Report the exact reason an installed SDK cannot be used."""
    runtime = RUNTIMES[target]
    version_header = sdk / "Include/eos_version.h"
    for path in (sdk / "Include/eos_sdk.h", version_header, sdk / "Bin" / runtime):
        if not path.is_file():
            return f"missing {path.relative_to(sdk)}"
    try:
        header = version_header.read_text()
        version = ".".join(re.search(rf"^#define EOS_{part}_VERSION\s+(\d+)", header, re.M)[1]
                           for part in ("MAJOR", "MINOR", "PATCH", "HOTFIX"))
    except (OSError, TypeError, UnicodeError):
        return "invalid Include/eos_version.h"
    if version != VERSION:
        return f"header version {version}, expected {VERSION}"
    try:
        if sha256(sdk / "Bin" / runtime) != RUNTIME_SHA256[runtime]:
            return f"{runtime} SHA-256 differs from the official {VERSION} binary"
    except OSError as error:
        return f"cannot read {runtime}: {error}"
    if target == "x86_64-pc-windows-msvc" and not (sdk / "Lib" / IMPORT_LIB).is_file():
        return f"missing Lib/{IMPORT_LIB}"
    return None


def validate_sdk(sdk, target):
    return sdk_problem(sdk, target) is None


def install_archive(archive, destination):
    """Only copy the pinned archive's headers, needed libraries and notices."""
    if sha256(archive) != ARCHIVE_SHA256:
        raise SystemExit("EOS SDK archive SHA-256 mismatch; refusing to use it.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / "SDK"
        with zipfile.ZipFile(archive) as source:
            names = set(source.namelist())
            required = {"SDK/Bin/" + name for name in RUNTIME_SHA256}
            required.add("SDK/Lib/" + IMPORT_LIB)
            required.add("ThirdPartyNotices/" + NOTICE)
            if not required <= names:
                raise SystemExit("EOS SDK archive is missing desktop libraries or notices.")
            for entry in source.infolist():
                name = entry.filename
                if entry.is_dir() or not (name.startswith("SDK/Include/") or name in required):
                    continue
                relative = Path(name).relative_to("SDK") if name.startswith("SDK/") else Path(NOTICE)
                output = staging / relative
                if not output.resolve().is_relative_to(staging.resolve()):
                    raise SystemExit("Unsafe EOS SDK archive entry.")
                output.parent.mkdir(parents=True, exist_ok=True)
                with source.open(entry) as src, output.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        if not all(validate_sdk(staging, target) for target in RUNTIMES):
            raise SystemExit("Extracted EOS SDK does not match pinned desktop binaries.")
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(staging), str(destination))


def local_archive():
    """Find an explicitly selected or already downloaded official SDK ZIP."""
    configured = os.environ.get("VI_EOS_SDK_ARCHIVE")
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if not candidate.is_file():
            raise SystemExit(f"VI_EOS_SDK_ARCHIVE file not found: {candidate}")
        return candidate
    downloads = Path.home() / "Downloads"
    try:
        candidates = sorted(downloads.glob("*.zip"))
    except OSError:
        return None
    # Limit discovery to plausible SDK names and accept only the pinned digest.
    for candidate in candidates:
        name = candidate.name.lower()
        if "eos" in name and ("sdk" in name or VERSION in name):
            try:
                if candidate.stat().st_size == ARCHIVE_SIZE and sha256(candidate) == ARCHIVE_SHA256:
                    return candidate
            except OSError:
                continue
    return None


def download_archive(archive):
    """Use normal HTTPS redirects/cookies; fall back to curl if urllib fails."""
    errors = []
    try:
        opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        request = urllib.request.Request(URL, headers={"User-Agent": "Voxel-Industry-Build/1"})
        with opener.open(request, timeout=120) as source, archive.open("wb") as output:
            shutil.copyfileobj(source, output)
        if sha256(archive) == ARCHIVE_SHA256:
            return
        errors.append("downloaded response did not match the official ZIP SHA-256")
    except (OSError, ValueError, http.client.HTTPException) as error:
        errors.append(str(error))
    curl = shutil.which("curl.exe" if os.name == "nt" else "curl")
    if curl:
        print("EOS download failed via Python; retrying with curl.", flush=True)
        try:
            subprocess.run([curl, "--fail", "--location", "--max-redirs", "10",
                            "--proto", "=https", "--proto-redir", "=https",
                            "--connect-timeout", "30", "--max-time", "900",
                            "--cookie", "", "--output", str(archive), URL], check=True)
            if sha256(archive) == ARCHIVE_SHA256:
                return
            errors.append("curl response did not match the official ZIP SHA-256")
        except (OSError, subprocess.CalledProcessError) as error:
            errors.append(f"curl failed: {error}")
    raise SystemExit(f"Unable to download official EOS SDK {VERSION}: " + "; ".join(errors)
                     + ". Download the C SDK from https://onlineservices.epicgames.com/sdk "
                     "and set VI_EOS_SDK_ARCHIVE to the original ZIP, or VI_EOS_SDK to its extracted SDK folder.")


def resolve_sdk(root, target):
    if target not in RUNTIMES:
        raise SystemExit(f"EOS distribution is not supported for {target}.")
    cache = root / "target" / "eos-sdk" / VERSION / "SDK"
    configured = os.environ.get("VI_EOS_SDK")
    explicit_archive = os.environ.get("VI_EOS_SDK_ARCHIVE")
    if configured and not explicit_archive:
        sdk = Path(configured).expanduser().resolve()
        # A ZIP extraction root commonly contains the SDK directory itself.
        if not (sdk / "Include/eos_sdk.h").is_file() and (sdk / "SDK/Include/eos_sdk.h").is_file():
            sdk = sdk / "SDK"
        problem = sdk_problem(sdk, target)
        if problem:
            raise SystemExit(f"VI_EOS_SDK at {sdk} is unsuitable for {target}: {problem}. "
                             f"Select the extracted EOS {VERSION} SDK folder or set VI_EOS_SDK_ARCHIVE to its official ZIP.")
        notice_path(sdk)
        return sdk
    if validate_sdk(cache, target) and (cache / NOTICE).is_file():
        return cache
    if not explicit_archive:
        # Prefer the exact SDK the developer already installed.
        for candidate in (Path(r"C:\EOS\SDK"), Path("/mnt/c/EOS/SDK"), Path.home() / "EOS" / "SDK"):
            if validate_sdk(candidate, target):
                try:
                    notice_path(candidate)
                except SystemExit:
                    continue
                return candidate.resolve()
    archive = local_archive()
    if archive:
        print(f"Installing pinned EOS C SDK {VERSION} from local ZIP: {archive}", flush=True)
        install_archive(archive, cache)
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading official EOS C SDK {VERSION} (one-time, desktop targets).", flush=True)
    try:
        with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
            archive = Path(tmp) / "eos.zip"
            download_archive(archive)
            install_archive(archive, cache)
    except (OSError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Unable to install EOS SDK {VERSION}: {error}. "
                         "Set VI_EOS_SDK_ARCHIVE to the original official ZIP or VI_EOS_SDK to the extracted SDK folder.") from None
    return cache


def require_credentials():
    missing = [name for name in CREDENTIALS if not os.environ.get(name, "").strip()]
    if missing:
        raise SystemExit("EOS release requires restricted game-client credentials: " + ", ".join(missing))


def notice_path(sdk):
    for path in (sdk / NOTICE, sdk.parent / "ThirdPartyNotices" / NOTICE,
                 sdk / "ThirdPartyNotices" / NOTICE, sdk.parent / NOTICE):
        if path.is_file():
            return path
    raise SystemExit(f"EOS third-party notice missing in {sdk}; use the official SDK archive.")
