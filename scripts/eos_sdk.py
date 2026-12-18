"""Resolve a pinned official desktop EOS C SDK without putting the SDK in Git."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import urllib.request
import zipfile

VERSION = "1.20.1.3"
URL = "https://onlineservices.epicgames.com/api/cosmos/sdk/download?archive_id=969&archive_type=sdk"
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


def validate_sdk(sdk, target):
    """Match headers and the exact binary used in this distribution."""
    name = RUNTIMES[target]
    try:
        version_header = (sdk / "Include/eos_version.h").read_text()
        version = ".".join(re.search(rf"^#define EOS_{part}_VERSION\s+(\d+)", version_header, re.M)[1]
                           for part in ("MAJOR", "MINOR", "PATCH", "HOTFIX"))
        return (version == VERSION and (sdk / "Include/eos_sdk.h").is_file()
                and sha256(sdk / "Bin" / name) == RUNTIME_SHA256[name]
                and (target != "x86_64-pc-windows-msvc" or (sdk / "Lib" / IMPORT_LIB).is_file()))
    except (OSError, TypeError, UnicodeError):
        return False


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


def resolve_sdk(root, target):
    if target not in RUNTIMES:
        raise SystemExit(f"EOS distribution is not supported for {target}.")
    configured = os.environ.get("VI_EOS_SDK")
    if configured:
        sdk = Path(configured).expanduser().resolve()
        if not validate_sdk(sdk, target):
            raise SystemExit(f"VI_EOS_SDK at {sdk} is incomplete or does not match EOS {VERSION}; "
                             "unset VI_EOS_SDK to install the pinned SDK automatically.")
        return sdk
    cache = root / "target" / "eos-sdk" / VERSION / "SDK"
    if validate_sdk(cache, target) and (cache / NOTICE).is_file():
        return cache
    # Prefer the exact SDK the developer already installed. WSL uses the same
    # Windows path through the mount. Use the official archive if not present.
    for candidate in (Path(r"C:\EOS\SDK"), Path("/mnt/c/EOS/SDK"), Path.home() / "EOS" / "SDK"):
        if validate_sdk(candidate, target) and ((candidate / NOTICE).is_file() or
                                                (candidate.parent / "ThirdPartyNotices" / NOTICE).is_file()):
            return candidate.resolve()
    cache.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading official EOS C SDK {VERSION} (one-time, desktop targets).", flush=True)
    try:
        with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
            archive = Path(tmp) / "eos.zip"
            request = urllib.request.Request(URL, headers={"User-Agent": "Voxel-Industry-Build/1"})
            with urllib.request.urlopen(request, timeout=120) as source, archive.open("wb") as output:
                shutil.copyfileobj(source, output)
            install_archive(archive, cache)
    except (OSError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Unable to install EOS SDK {VERSION}: {error}. "
                         "Download the matching C SDK from Epic and set VI_EOS_SDK.") from None
    return cache


def require_credentials():
    missing = [name for name in CREDENTIALS if not os.environ.get(name, "").strip()]
    if missing:
        raise SystemExit("EOS release requires restricted game-client credentials: " + ", ".join(missing))


def notice_path(sdk):
    for path in (sdk / NOTICE, sdk.parent / "ThirdPartyNotices" / NOTICE):
        if path.is_file():
            return path
    raise SystemExit(f"EOS third-party notice missing in {sdk}; use the official SDK archive.")
