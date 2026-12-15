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
from distribution import distribution_dir

spec = importlib.util.spec_from_file_location("build_all", Path(__file__).with_name("build-all.py"))
build_all = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_all)


class PackagingTests(unittest.TestCase):
    def test_warning_is_silent_without_remote_or_changes(self):
        for remote, status in (([], " M tracked"), (["macos-arm64"], "")):
            with self.subTest(remote=remote), \
                    patch.object(build_all, "capture", return_value=status), \
                    patch("builtins.input") as prompt, \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                build_all.warn_uncommitted_changes(remote)
                self.assertEqual(output.getvalue(), "")
                prompt.assert_not_called()

    def test_dirty_tree_warns_without_confirmation(self):
        for status in (" M tracked", "M  staged", "?? new-file"):
            with self.subTest(status=status), \
                    patch.object(build_all, "capture", return_value=status) as capture, \
                    patch("builtins.input") as prompt, \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                build_all.warn_uncommitted_changes(["macos-arm64"])
                capture.assert_called_once_with("git", "status", "--porcelain", "--untracked-files=normal")
                self.assertIn("запушенный коммит", output.getvalue())
                self.assertIn("результат будет отличаться", output.getvalue())
                prompt.assert_not_called()

    def test_manifest_version_selects_separate_output_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous = self.versioned_output(root, "1.2.3")
            previous.mkdir(parents=True)
            (previous / "keep").write_bytes(b"old release")
            self.versioned_output(root, "1.2.4")
            self.assertEqual(distribution_dir(root), root / "dist/v1.2.4")
            self.assertEqual((previous / "keep").read_bytes(), b"old release")

    def test_version_cannot_escape_distribution_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root, "../../elsewhere")
            with self.assertRaises(SystemExit):
                distribution_dir(root)

    def versioned_output(self, root, version="1.2.3"):
        (root / "Cargo.toml").write_text(f'[workspace.package]\nversion = "{version}"\n', encoding="utf-8")
        return root / "dist" / f"v{version}"

    def make_package(self, root, name):
        folder = root / name
        (folder / "assets").mkdir(parents=True)
        (folder / "assets" / "materials.ron").write_text("fixture", encoding="ascii")
        binary = folder / ("voxel-industry.exe" if name.startswith("windows-") else "voxel-industry")
        binary.write_bytes(b"test executable")
        with contextlib.redirect_stdout(io.StringIO()):
            archive = package.archive_package(folder, name)
        return archive

    def test_export_shader_cache_only_bundles_generated_blobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            executable = root / "voxel-industry"
            executable.write_bytes(b"fixture")
            package_dir = root / "package"
            package_dir.mkdir()

            def fake_run(command, **kwargs):
                self.assertEqual(command, [str(executable), "--precompile-shaders"])
                self.assertTrue(kwargs["check"])
                cache = Path(kwargs["env"]["VI_SHADER_CACHE_DIR"])
                self.assertNotEqual(cache, package_dir)
                (cache / "adapter-wgpu30-v1.bin").write_bytes(b"generated")
                (cache / "ignored.tmp").write_bytes(b"partial")
                (cache / "other.bin").write_bytes(b"unrelated")

            with patch.object(package.subprocess, "run", side_effect=fake_run):
                package.export_shader_cache(executable, package_dir)
            self.assertEqual(list((package_dir / "shader-cache").iterdir()),
                             [package_dir / "shader-cache/adapter-wgpu30-v1.bin"])
            self.assertEqual((package_dir / "shader-cache/adapter-wgpu30-v1.bin").read_bytes(),
                             b"generated")

    def test_export_shader_cache_requires_nonempty_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(package.subprocess, "run"), self.assertRaises(SystemExit):
                package.export_shader_cache(root / "voxel-industry", root)
            self.assertFalse((root / "shader-cache").exists())

    def test_build_all_forwards_shader_flag_only_when_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = self.versioned_output(root)
            (output / "windows-x64").mkdir(parents=True)
            for enabled in (False, True):
                flags = ["--precompile-shaders"] if enabled else []
                args = ["build-all.py", "--local", "--platforms", "windows-x64", *flags]
                with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", args), \
                        patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                        patch.object(build_all, "capture", return_value=""), \
                        patch.object(build_all, "run") as run, contextlib.redirect_stdout(io.StringIO()):
                    build_all.main()
                    run.assert_called_once_with(sys.executable, str(root / "scripts/package.py"), *flags)

    def test_target_os_controls_filename_and_suffix(self):
        self.assertEqual(package.target_platform("x86_64-unknown-linux-gnu"), ("linux-x64", ""))
        self.assertEqual(package.target_platform("aarch64-apple-darwin"), ("macos-arm64", ""))
        self.assertEqual(package.target_platform("x86_64-pc-windows-msvc"), ("windows-x64", ".exe"))

    def test_unix_archive_has_executable_mode_and_valid_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = self.make_package(Path(tmp), "linux-x64")
            with tarfile.open(archive) as tar:
                self.assertEqual(tar.getmember("voxel-industry-linux-x64/voxel-industry").mode, 0o755)
                self.assertEqual(tar.getmember("voxel-industry-linux-x64/assets/materials.ron").mode, 0o644)
            checksum = archive.with_name(archive.name + ".sha256").read_text(encoding="ascii")
            self.assertEqual(checksum, f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n")

    def test_download_keeps_archive_checksum_and_extracted_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = self.versioned_output(root)
            download = root / "download"
            download.mkdir()
            nested = download / "v1.2.3"
            nested.mkdir()
            archive = self.make_package(nested, "macos-arm64")
            with patch.object(build_all, "ROOT", root):
                build_all.retain_download(download, "macos-arm64")
            self.assertEqual((output / archive.name).read_bytes(), archive.read_bytes())
            self.assertTrue((output / (archive.name + ".sha256")).is_file())
            self.assertEqual((output / "macos-arm64/voxel-industry").read_bytes(), b"test executable")

    def test_bad_checksum_does_not_replace_existing_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = self.versioned_output(root)
            archive = self.make_package(root, "linux-x64")
            archive.write_bytes(b"corrupted archive")
            existing = output / "linux-x64"
            existing.mkdir(parents=True)
            (existing / "keep").write_text("keep", encoding="ascii")
            with patch.object(build_all, "ROOT", root), self.assertRaises(SystemExit):
                build_all.retain_download(root, "linux-x64")
            self.assertTrue((existing / "keep").is_file())

    def test_unpack_refuses_destination_outside_dist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            with patch.object(build_all, "ROOT", root), self.assertRaises(SystemExit):
                build_all.unpack(root / "not-opened.tar.gz", root / "linux-x64")

    def test_cross_linux_does_not_call_wsl_or_ci(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = self.versioned_output(root)
            (output / "linux-x64").mkdir(parents=True)
            args = ["build-all.py", "--local", "--platforms", "linux-x64", "--linux-builder", "cross"]
            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", args), \
                    patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                    patch.object(build_all, "capture", return_value=""), \
                    patch.object(build_all, "wsl_root") as wsl, patch.object(build_all, "run") as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                build_all.main()
                wsl.assert_not_called()
                run.assert_called_once_with(sys.executable, str(root / "scripts/package.py"),
                                            "--target", "x86_64-unknown-linux-gnu")


if __name__ == "__main__":
    unittest.main()
