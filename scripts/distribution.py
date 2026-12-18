"""Shared output location for native packages."""
import re
import sys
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
    return root / "dist" / f"{release_tag(root)}-{profile}"


def process_exit_status(error):
    """Preserve normal child exit codes without returning a negative signal code."""
    return error.returncode if error.returncode > 0 else 1


def report_process_failure(error, message):
    """Print captured diagnostics only when the child did not already stream them."""
    for output in (error.stdout, error.stderr):
        if output:
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            print(output.rstrip(), file=sys.stderr)
    print(f"{message} (exit code {error.returncode}).", file=sys.stderr)
    return process_exit_status(error)
