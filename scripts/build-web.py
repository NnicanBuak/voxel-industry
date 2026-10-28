#!/usr/bin/env python3
"""Build dist/vX.Y.Z/web and its ZIP archive; optionally serve the game on localhost."""
import argparse
import hashlib
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import tomllib

from distribution import distribution_dir

ROOT = Path(__file__).resolve().parent.parent
TARGET = "wasm32-unknown-unknown"


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-tools", action="store_true", help="install the WASM target and matching wasm-bindgen CLI")
    parser.add_argument("--debug", action="store_true", help="use the development profile")
    parser.add_argument("--skip-build", action="store_true", help="package the existing WASM build without recompiling")
    parser.add_argument("--serve", action="store_true", help="serve the result at http://localhost:8080")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    # The CLI and Rust library must use exactly the same wasm-bindgen version.
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    version = next(p["version"] for p in lock["package"] if p["name"] == "wasm-bindgen")
    cli = shutil.which("wasm-bindgen")
    installed = subprocess.run([cli, "--version"], capture_output=True, text=True, check=True).stdout.strip().split()[-1] if cli else None
    if args.install_tools:
        run("rustup", "target", "add", TARGET)
        if installed != version:
            run("cargo", "install", "wasm-bindgen-cli", "--version", version, "--locked", "--force")
        cli = shutil.which("wasm-bindgen")
    elif installed != version:
        parser.error(f"requires wasm-bindgen-cli {version}; run python scripts/build-web.py --install-tools")
    command = ["cargo", "build", "--locked", "-p", "vi_game", "--bin", "voxel-industry", "--target", TARGET]
    if not args.debug:
        command.append("--release")
    if not args.skip_build:
        run(*command)
    profile = "debug" if args.debug else "release"
    output = distribution_dir(ROOT) / "web"
    output.mkdir(parents=True, exist_ok=True)
    run(cli, str(ROOT / "target" / TARGET / profile / "voxel-industry.wasm"),
        "--target", "web", "--out-dir", str(output), "--out-name", "voxel_industry", "--no-typescript")
    shutil.copyfile(ROOT / "web.html", output / "index.html")
    archive = Path(shutil.make_archive(str(output.parent / "voxel-industry-web"), "zip", root_dir=output))
    archive.with_name(archive.name + ".sha256").write_text(
        f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n", encoding="ascii",
    )
    print(f"Web build: {output}", flush=True)
    print(f"Archive: {archive}", flush=True)
    if args.serve:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(SimpleHTTPRequestHandler, directory=str(output)))
        print(f"Open http://localhost:{args.port} (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
