"""Shared output location for native and browser packages."""
import re
import tomllib


def distribution_dir(root):
    manifest = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    version = manifest["workspace"]["package"]["version"]
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise SystemExit("workspace.package.version must have the form X.Y.Z")
    return root / "dist" / f"v{version}"
