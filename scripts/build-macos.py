#!/usr/bin/env python3
"""Build and package the native Apple Silicon executable. Run on macOS."""
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parent.parent
TARGET = "aarch64-apple-darwin"
NAME = "voxel-industry-macos-arm64"


def main():
    if platform.system() != "Darwin":
        raise SystemExit("Run this script on macOS with Xcode Command Line Tools and Rust installed.")
    subprocess.run(["xcrun", "--find", "clang"], check=True)
    subprocess.run(["rustup", "target", "add", TARGET], check=True)
    # Keep packaging independent of the caller's working directory and target-dir config.
    target_dir = ROOT / "target" / "macos"
    env = dict(os.environ, CARGO_TARGET_DIR=str(target_dir))
    subprocess.run(
        ["cargo", "build", "--locked", "--release", "-p", "vi_game", "--target", TARGET],
        cwd=ROOT, env=env, check=True,
    )
    binary = target_dir / TARGET / "release" / "voxel-industry"
    # Never publish a package containing an executable of the wrong architecture.
    arch = subprocess.check_output(["lipo", "-archs", str(binary)], text=True).strip()
    if arch != "arm64":
        raise SystemExit(f"Expected arm64 executable, got {arch!r}")
    subprocess.run(["codesign", "--force", "--sign", "-", str(binary)], check=True)
    subprocess.run(["codesign", "--verify", "--strict", str(binary)], check=True)
    package = target_dir / NAME
    package.mkdir(parents=True, exist_ok=True)
    executable = package / "voxel-industry"
    shutil.copy2(binary, executable)
    executable.chmod(0o755)
    launcher = package / "Play.command"
    with launcher.open("w", encoding="utf-8", newline="\n") as file:
        file.write('#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\nexec ./voxel-industry "$@"\n')
    launcher.chmod(0o755)
    readme = package / "README.txt"
    readme.write_text(
        "Voxel Industry — Apple Silicon (ARM64)\n\n"
        "Распакуйте архив в доступную для записи папку и откройте Play.command.\n"
        "Через Терминал: ./voxel-industry --backend metal\n"
        "Для первого запуска небольшого мира: ./voxel-industry --radius 256\n"
        "Настройки assets/ и отчёты logs/ создаются рядом с игрой.\n"
        "Ресурсы и шейдеры встроены; Rust для запуска не нужен.\n"
        "Это локальная ad-hoc подпись, без Apple notarization. Если macOS блокирует\n"
        "файл, разрешите его открытие в настройках конфиденциальности и безопасности,\n"
        "только если доверяете источнику сборки.\n"
        "Совместимость рендера и производительность нужно проверить на вашем Mac.\n",
        encoding="utf-8",
    )
    output = ROOT / "dist"
    output.mkdir(exist_ok=True)
    archive = output / f"{NAME}.tar.gz"
    # Enumerate distribution files so a previous launch's settings/logs cannot leak.
    with tarfile.open(archive, "w:gz") as tar:
        for source in (executable, launcher, readme):
            tar.add(source, arcname=f"{NAME}/{source.name}")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(archive.suffix + ".sha256").write_text(
        f"{digest}  {archive.name}\n", encoding="ascii",
    )
    print(f"Package: {archive}")


if __name__ == "__main__":
    main()
