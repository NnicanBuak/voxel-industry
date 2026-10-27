"""Local packaging checks without compilers, network access or CI dispatch."""
import contextlib
import hashlib
import importlib.util
import io
import sys
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import package

spec = importlib.util.spec_from_file_location("build_all", Path(__file__).with_name("build-all.py"))
build_all = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_all)


class PackagingTests(unittest.TestCase):
    def make_package(self, root, name):
        folder = root / name
        (folder / "assets").mkdir(parents=True)
        (folder / "assets" / "world.ron").write_text("fixture", encoding="ascii")
        binary = folder / ("voxel-industry.exe" if name.startswith("windows-") else "voxel-industry")
        binary.write_bytes(b"test executable")
        with contextlib.redirect_stdout(io.StringIO()):
            archive = package.archive_package(folder, name)
        return archive

    def test_target_os_controls_filename_and_suffix(self):
        self.assertEqual(package.target_platform("x86_64-unknown-linux-gnu"), ("linux-x64", ""))
        self.assertEqual(package.target_platform("aarch64-apple-darwin"), ("macos-arm64", ""))
        self.assertEqual(package.target_platform("x86_64-pc-windows-msvc"), ("windows-x64", ".exe"))

    def test_unix_archive_has_executable_mode_and_valid_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = self.make_package(Path(tmp), "linux-x64")
            with tarfile.open(archive) as tar:
                self.assertEqual(tar.getmember("voxel-industry-linux-x64/voxel-industry").mode, 0o755)
                self.assertEqual(tar.getmember("voxel-industry-linux-x64/assets/world.ron").mode, 0o644)
            checksum = archive.with_name(archive.name + ".sha256").read_text(encoding="ascii")
            self.assertEqual(checksum, f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n")

    def test_download_keeps_archive_checksum_and_extracted_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            download = root / "download"
            download.mkdir()
            archive = self.make_package(download, "macos-arm64")
            with patch.object(build_all, "ROOT", root):
                build_all.retain_download(download, "macos-arm64")
            self.assertEqual((root / "dist" / archive.name).read_bytes(), archive.read_bytes())
            self.assertTrue((root / "dist" / (archive.name + ".sha256")).is_file())
            self.assertEqual((root / "dist/macos-arm64/voxel-industry").read_bytes(), b"test executable")

    def test_bad_checksum_does_not_replace_existing_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = self.make_package(root, "linux-x64")
            archive.write_bytes(b"corrupted archive")
            existing = root / "dist/linux-x64"
            existing.mkdir(parents=True)
            (existing / "keep").write_text("keep", encoding="ascii")
            with patch.object(build_all, "ROOT", root), self.assertRaises(SystemExit):
                build_all.retain_download(root, "linux-x64")
            self.assertTrue((existing / "keep").is_file())

    def test_unpack_refuses_destination_outside_dist(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(build_all, "ROOT", Path(tmp)), self.assertRaises(SystemExit):
                build_all.unpack(Path(tmp) / "not-opened.tar.gz", Path(tmp) / "linux-x64")

    def test_cross_linux_does_not_call_wsl_or_ci(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dist/linux-x64").mkdir(parents=True)
            args = ["build-all.py", "--local", "--platforms", "linux-x64", "--linux-builder", "cross"]
            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", args), \
                    patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                    patch.object(build_all, "wsl_root") as wsl, patch.object(build_all, "run") as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                build_all.main()
                wsl.assert_not_called()
                run.assert_called_once_with(sys.executable, str(root / "scripts/package.py"),
                                            "--target", "x86_64-unknown-linux-gnu")


if __name__ == "__main__":
    unittest.main()
