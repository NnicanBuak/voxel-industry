"""Shared output location for native packages."""
import re
import tomllib


def release_tag(root):
    manifest = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    version = manifest["workspace"]["package"]["version"]
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise SystemExit("workspace.package.version must have the form X.Y.Z")
    return f"v{version}"


def distribution_dir(root, profile="release"):
    if profile not in ("debug", "release"):
        raise ValueError(f"Unsupported package profile: {profile}")
    return root / "dist" / f"{profile}-{release_tag(root)}"
