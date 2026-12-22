"""Local packaging checks without compilers, network access or CI dispatch."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sys
import subprocess
from pathlib import Path
import tarfile
import tempfile
import unittest
import zipfile
import urllib.error
from unittest.mock import call, patch

import package
import eos_sdk
from distribution import distribution_dir, release_tag

spec = importlib.util.spec_from_file_location("build_all", Path(__file__).with_name("build-all.py"))
build_all = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_all)


class PackagingTests(unittest.TestCase):
    def setUp(self):
        # Test the package workflow without network/compiler; fixture libraries
        # have their own digests and cannot be mistaken for production SDKs.
        fixtures = tempfile.TemporaryDirectory()
        self.addCleanup(fixtures.cleanup)
        self.sdk = Path(fixtures.name)
        (self.sdk / eos_sdk.NOTICE).write_text("EOS fixture notice")
        mock_sdk = patch.object(eos_sdk, "resolve_sdk", return_value=self.sdk)
        mock_sdk.start()
        self.addCleanup(mock_sdk.stop)
        hashes = patch.dict(eos_sdk.RUNTIME_SHA256, {
            name: hashlib.sha256(name.encode()).hexdigest() for name in eos_sdk.RUNTIME_SHA256
        }, clear=True)
        hashes.start()
        self.addCleanup(hashes.stop)

    def linked_fixture(self, data, name):
        runtime = package.EOS_PACKAGES[name]
        link = f"@rpath/{runtime}\0@loader_path\0" if name.startswith("macos-") else (
            f"{runtime}\0$ORIGIN\0" if name.startswith("linux-") else f"{runtime}\0")
        return data + link.encode()

    def fake_eos_build(self, path, target):
        runtime = eos_sdk.RUNTIMES[target]
        (path / runtime).write_bytes(runtime.encode())
        (path / "vi-eos-runtime.txt").write_text(runtime)

    def test_drive_folder_selection(self):
        for url in ("folder-Ab_12", "https://drive.google.com/drive/folders/folder-Ab_12?usp=sharing",
                    "https://drive.google.com/drive/u/0/folders/folder-Ab_12/"):
            self.assertEqual(build_all.drive_folder_id(url), "folder-Ab_12")
        for value in ("https://other.example/drive/folders/abc", "https://drive.google.com/file/d/abc",
                      "https://drive.google.com@other.example/drive/folders/abc", "https://["):
            with self.assertRaises(SystemExit):
                build_all.drive_folder_id(value)
        from argparse import Namespace
        args = Namespace(drive_folder=None, no_drive=False)
        with patch.object(sys.stdin, "isatty", return_value=True), patch.object(build_all, "load_drive_settings", return_value={}), \
                patch("builtins.input", side_effect=["y", "folder1"]) as prompt:
            self.assertEqual(build_all.choose_drive_folder(args), "folder1")
            self.assertIn("(y/N)", prompt.call_args_list[0].args[0])
            self.assertIn("folder URL", prompt.call_args_list[1].args[0])
        with patch.object(sys.stdin, "isatty", return_value=True), patch("builtins.input", return_value="") as prompt, \
                patch.object(build_all, "load_drive_settings") as load:
            self.assertIsNone(build_all.choose_drive_folder(args))
            prompt.assert_called_once()
            load.assert_not_called()
        with patch.object(sys.stdin, "isatty", return_value=False), patch("builtins.input") as prompt, \
                patch.object(build_all, "load_drive_settings", return_value={}):
            self.assertIsNone(build_all.choose_drive_folder(args))
            prompt.assert_not_called()
        args.no_drive = True
        with patch("builtins.input") as prompt:
            self.assertIsNone(build_all.choose_drive_folder(args))
            prompt.assert_not_called()

    def test_first_drive_prompt_is_remembered_even_if_build_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            target = root / "Мой диск" / "Voxel Industry"
            target.mkdir(parents=True)
            replacement = root / "New Drive folder"
            replacement.mkdir()
            args = ["build-all.py", "--debug", "--platforms", "windows-x64"]
            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", args), \
                    patch.object(sys.stdin, "isatty", return_value=True), \
                    patch("builtins.input", side_effect=["y", str(target), "Y", str(replacement), "y", ""]) as prompt, \
                    patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                    patch.object(build_all, "run_package", side_effect=SystemExit(101)):
                with self.assertRaises(SystemExit):
                    build_all.main()
                self.assertEqual(build_all.load_drive_settings(), {"folder": str(target), "remote": "vi-drive"})
                self.assertEqual(prompt.call_count, 2)
                with self.assertRaises(SystemExit):
                    build_all.main()
                self.assertEqual(build_all.load_drive_settings(), {"folder": str(replacement), "remote": "vi-drive"})
                with patch.object(build_all, "prepare_drive", wraps=build_all.prepare_drive) as prepare:
                    with self.assertRaises(SystemExit):
                        build_all.main()
                    prepare.assert_called_once_with(replacement, "vi-drive")
                self.assertEqual(prompt.call_count, 6)

    def test_saved_drive_override_skip_and_forget(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(build_all, "ROOT", root):
                build_all.save_drive_settings("test-folder", "other-remote")
                args = Namespace(drive_folder=None, no_drive=False, drive_remote=None)
                with patch.object(sys.stdin, "isatty", return_value=False), patch("builtins.input") as prompt:
                    self.assertEqual(build_all.choose_drive_folder(args), "test-folder")
                    self.assertEqual(args.drive_remote, "other-remote")
                    args.no_drive = True
                    self.assertIsNone(build_all.choose_drive_folder(args))
                    self.assertEqual(build_all.load_drive_settings()["folder"], "test-folder")
                    args = Namespace(drive_folder="new-folder", no_drive=False, drive_remote="new-remote")
                    self.assertEqual(build_all.choose_drive_folder(args), "new-folder")
                    build_all.save_drive_settings("new-folder", args.drive_remote)
                    self.assertEqual(build_all.load_drive_settings(), {"folder": "new-folder", "remote": "new-remote"})
                    prompt.assert_not_called()
                with patch.object(sys, "argv", ["build-all.py", "--forget-drive-folder"]), \
                        patch.object(build_all, "host_platform_name") as host:
                    build_all.main()
                    self.assertFalse(build_all.drive_settings_path().exists())
                    host.assert_not_called()

    def test_synced_folder_path_requires_no_rclone(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "Google Drive" / "Voxel Industry"
            target.mkdir(parents=True)
            args = Namespace(drive_folder='"' + str(target) + '"', no_drive=False)
            self.assertEqual(build_all.choose_drive_folder(args), target)
            with patch.object(build_all.shutil, "which") as which, patch.object(build_all, "capture") as capture:
                self.assertEqual(build_all.prepare_drive(target, "vi-drive"), target)
                which.assert_not_called()
                capture.assert_not_called()
            with self.assertRaises(SystemExit):
                build_all.prepare_drive(target / "missing", "vi-drive")

    def test_synced_folder_upload_copies_verified_files_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            output = distribution_dir(root, "debug")
            target = root / "sync folder"
            target.mkdir()
            expected = []
            for name in ("windows-x64", "macos-arm64"):
                archive = self.make_package(output, name, "debug")
                expected.append(build_all.verified_archive(archive)[0])
            self.make_package(output, "linux-x64", "debug")
            dest = target / output.name
            dest.mkdir()
            sentinel = dest / "keep.txt"
            sentinel.write_bytes(b"keep")
            with patch.object(build_all, "run") as run, contextlib.redirect_stdout(io.StringIO()) as stdout:
                build_all.upload_drive(target, output, ["windows-x64", "macos-arm64"], "debug")
                run.assert_not_called()
                self.assertIn("Check Google Drive for desktop for cloud sync completion", stdout.getvalue())
            self.assertEqual({p.name for p in dest.iterdir()}, {"keep.txt", *(p.name for p in expected)})
            for path in expected:
                self.assertEqual(path.read_bytes(), (dest / path.name).read_bytes())
                self.assertTrue(path.with_name(path.name + ".sha256").is_file())
                self.assertFalse((dest / (path.name + ".sha256")).exists())
            self.assertEqual(sentinel.read_bytes(), b"keep")

    def test_synced_folder_corrupt_staged_copy_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target = root / "source", root / "target"
            source.write_bytes(b"new")
            target.write_bytes(b"old")
            with patch.object(build_all.shutil, "copyfile", side_effect=lambda src, dest: Path(dest).write_bytes(b"bad")):
                with self.assertRaisesRegex(OSError, "checksum mismatch"):
                    build_all.copy_to_synced_folder(source, target)
            self.assertEqual(target.read_bytes(), b"old")
            self.assertEqual(set(root.iterdir()), {source, target})
            build_all.copy_to_synced_folder(source, target)
            self.assertEqual(target.read_bytes(), b"new")

    def test_drive_preflight_requires_actual_drive_remote(self):
        with patch.object(build_all.shutil, "which", return_value="rclone"), \
                patch.object(build_all, "capture", side_effect=["vi-drive: drive\nother: local", ""]) as capture:
            self.assertEqual(build_all.prepare_drive("folder1", "vi-drive"), ("vi-drive", "folder1"))
            capture.assert_has_calls([call("rclone", "listremotes", "--long"),
                call("rclone", "lsf", "vi-drive:", "--drive-root-folder-id", "folder1", "--max-depth", "1")])
        with patch.object(build_all.shutil, "which", return_value="rclone"), \
                patch.object(build_all, "capture", return_value="vi-drive: local"):
            with self.assertRaises(SystemExit):
                build_all.prepare_drive("folder1", "vi-drive")

    def test_drive_upload_only_selected_verified_archives_in_profile_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            output = distribution_dir(root, "debug")
            output.mkdir(parents=True)
            selected = ("windows-x64", "macos-arm64")
            for name in (*selected, "linux-x64"):
                self.make_package(output, name, "debug")
            with patch.object(build_all, "run") as run:
                build_all.upload_drive(("vi-drive", "test-folder"), output, selected, "debug")
                expected = [build_all.verified_archive(build_all.package_archive(output, name))[0]
                            for name in selected]
                self.assertEqual(run.call_args_list, [
                    call("rclone", "copyto", str(file), "vi-drive:v1.2.3-debug/" + file.name,
                         "--drive-root-folder-id", "test-folder", "--checksum", "--progress") for file in expected])
                run.reset_mock()
                build_all.package_archive(output, "macos-arm64").write_bytes(b"corrupt")
                with self.assertRaises(SystemExit):
                    build_all.upload_drive(("vi-drive", "test-folder"), output, selected, "debug")
                run.assert_not_called()

    def test_drive_transfer_failure_keeps_archive_and_retry_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            output = distribution_dir(root, "debug")
            archive = self.make_package(output, "macos-arm64", "debug")
            with patch.object(build_all, "run", side_effect=subprocess.CalledProcessError(5, ["rclone"])), \
                    contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(subprocess.CalledProcessError):
                    build_all.upload_drive(("vi-drive", "folder1"), output, ["macos-arm64"], "debug")
            self.assertTrue(archive.is_file())
            self.assertIn("--upload-only --debug --platforms macos-arm64", stderr.getvalue())

    def test_drive_upload_only_bypasses_build_and_ci(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            args = ["build-all.py", "--debug", "--upload-only", "--platforms", "macos-arm64",
                    "--drive-folder", "folder1"]
            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", args), \
                    patch.object(build_all, "prepare_drive", return_value=("vi-drive", "folder1")), \
                    patch.object(build_all, "upload_drive") as upload, \
                    patch.object(build_all, "host_platform_name") as host, \
                    patch.object(build_all, "dispatch_and_wait") as dispatch, patch.object(build_all, "run") as run:
                build_all.main()
                upload.assert_called_once_with(("vi-drive", "folder1"), distribution_dir(root, "debug"), ["macos-arm64"], "debug")
                host.assert_not_called()
                dispatch.assert_not_called()
                run.assert_not_called()

    def test_legacy_upload_only_retains_old_local_folder_and_uses_new_drive_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            legacy = root / "dist" / "debug-v1.2.3"
            legacy.mkdir(parents=True)
            args = ["build-all.py", "--debug", "--upload-only", "--platforms", "macos-arm64",
                    "--drive-folder", "folder1"]
            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", args), \
                    patch.object(build_all, "prepare_drive", return_value=("vi-drive", "folder1")), \
                    patch.object(build_all, "upload_drive") as upload:
                build_all.main()
                upload.assert_called_once_with(("vi-drive", "folder1"), legacy, ["macos-arm64"], "debug",
                                               folder_name="v1.2.3-debug")
                self.assertTrue(legacy.is_dir())

    def test_drive_upload_is_after_remote_archive_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            output = distribution_dir(root, "debug")
            (output / "macos-arm64").mkdir(parents=True)
            args = ["build-all.py", "--debug", "--platforms", "macos-arm64", "--drive-folder", "folder1"]
            events = []
            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", args), \
                    patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                    patch.object(build_all, "prepare_remote_debug", return_value=("owner/repo", "main", "a" * 40, "v1.2.3")), \
                    patch.object(build_all, "prepare_drive", return_value=("vi-drive", "folder1")), \
                    patch.object(build_all, "require_release_checkout"), patch.object(build_all, "require_pushed_revision"), \
                    patch.object(build_all, "dispatch_and_wait", side_effect=lambda *a: events.append("dispatch") or 42), \
                    patch.object(build_all, "run"), \
                    patch.object(build_all, "retain_download", side_effect=lambda *a: events.append("retain")), \
                    patch.object(build_all, "upload_drive", side_effect=lambda *a: events.append("upload")) as upload:
                build_all.main()
                self.assertEqual(events, ["dispatch", "retain", "upload"])
                upload.assert_called_once_with(("vi-drive", "folder1"), output, ["macos-arm64"], "debug")

    def test_cargo_failure_keeps_original_diagnostic_and_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            def failed_cargo(*args, **kwargs):
                print("error[E0432]: unresolved import", file=sys.stderr)
                raise subprocess.CalledProcessError(101, args[0])
            with patch.object(package, "ROOT", root), \
                    patch.object(sys, "argv", ["package.py", "--debug", "--target", "x86_64-pc-windows-msvc"]), \
                    patch.object(package, "prepare_build_toolchain", return_value=["cargo"]), \
                    patch.object(package.subprocess, "run", side_effect=failed_cargo), \
                    contextlib.redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(package.cli(), 101)
            self.assertIn("error[E0432]: unresolved import", stderr.getvalue())
            self.assertIn("Cargo build failed for windows-x64 (debug)", stderr.getvalue())
            self.assertIn("exit code 101", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())
            self.assertFalse((root / "dist").exists())

    def test_msvc_packages_disable_incremental_codegen_only_for_msvc(self):
        targets = ("x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu")
        for target in targets:
            for debug in (False, True):
                with self.subTest(target=target, debug=debug), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    self.versioned_output(root)
                    args = ["package.py", "--target", target] + (["--debug"] if debug else [])
                    with patch.object(package, "ROOT", root), patch.object(sys, "argv", args), \
                            patch.dict(os.environ, {"CARGO_INCREMENTAL": "1"}), \
                            patch.object(package, "prepare_build_toolchain", return_value=["cargo"]), \
                            patch.object(package.subprocess, "run", side_effect=subprocess.CalledProcessError(101, ["cargo"])) as run, \
                            contextlib.redirect_stderr(io.StringIO()):
                        self.assertEqual(package.cli(), 101)
                        env = run.call_args.kwargs["env"]
                        self.assertEqual(env["CARGO_INCREMENTAL"], "0" if target.endswith("-windows-msvc") else "1")
                        self.assertEqual(os.environ["CARGO_INCREMENTAL"], "1")
                        self.assertEqual(env["CARGO_TARGET_DIR"], str(root / "target/package"))

    def test_build_all_cli_does_not_repeat_a_failed_child_diagnostic(self):
        # Exercise the actual Python entry point and child process, not just a
        # mocked exception. A fixture child stands in for failed package.py.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            scripts = root / "scripts"
            scripts.mkdir()
            for filename in ("build-all.py", "distribution.py", "eos_sdk.py"):
                (scripts / filename).write_bytes(Path(__file__).with_name(filename).read_bytes())
            (scripts / "package.py").write_text(
                "import sys\n"
                "def host_platform(machine): return ('x86_64-unknown-linux-gnu','linux-x64','')\n"
                "if __name__ == '__main__':\n"
                "    print('error[E0000]: fixture compiler error', file=sys.stderr)\n"
                "    print('Cargo build failed for linux-x64 (debug) (exit code 101).', file=sys.stderr)\n"
                "    sys.exit(101)\n", encoding="utf-8")
            result = subprocess.run([sys.executable, str(scripts / "build-all.py"), "--debug"],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 101)
            self.assertEqual(result.stderr.count("fixture compiler error"), 1)
            self.assertEqual(result.stderr.count("Cargo build failed"), 1)
            self.assertNotIn("Traceback", result.stderr)
            self.assertNotIn("Builds in", result.stdout)

    def test_failed_release_package_blocks_dispatch_and_preserves_return_code(self):
        with patch.object(sys, "argv", ["build-all.py", "--release"]), \
                patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                patch.object(build_all, "prepare_release", return_value=("owner/repo", "main", "a" * 40, "v1.2.3")), \
                patch.object(build_all, "wsl_root", return_value="/mnt/c/project"), \
                patch.object(build_all, "run", side_effect=subprocess.CalledProcessError(101, ["package.py"])), \
                patch.object(build_all, "dispatch_and_wait") as dispatch:
            with self.assertRaises(SystemExit) as exc:
                build_all.main()
            self.assertEqual(exc.exception.code, 101)
            dispatch.assert_not_called()

    def test_wsl_debug_failure_preserves_cargo_status_without_a_second_trace(self):
        with patch.object(sys, "argv", ["build-all.py", "--debug", "--platforms", "linux-x64"]), \
                patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                patch.object(build_all, "wsl_root", return_value="/mnt/c/project"), \
                patch.object(build_all, "run", side_effect=subprocess.CalledProcessError(101, ["wsl"])), \
                contextlib.redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaises(SystemExit) as exc:
                build_all.cli()
            self.assertEqual(exc.exception.code, 101)
            self.assertEqual(stderr.getvalue(), "")

    def test_generic_process_failure_prints_captured_output_once(self):
        error = subprocess.CalledProcessError(7, ["gh"], output="API error", stderr="authentication failed")
        with patch.object(build_all, "main", side_effect=error), contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(build_all.cli(), 7)
        self.assertIn("API error", stderr.getvalue())
        self.assertIn("authentication failed", stderr.getvalue())
        self.assertIn("Build command failed: gh (exit code 7)", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_default_windows_build_never_dispatches_ci(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = self.versioned_output(root)
            for name in ("windows-x64", "linux-x64"):
                (output / name).mkdir(parents=True)
            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", ["build-all.py"]), \
                    patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                    patch.object(build_all, "wsl_root", return_value="/mnt/c/project") as wsl, \
                    patch.object(build_all, "run") as run, patch.object(build_all, "prepare_release") as prepare, \
                    patch.object(build_all, "dispatch_and_wait") as dispatch, patch.object(build_all, "publish_release") as publish, \
                    contextlib.redirect_stdout(io.StringIO()):
                build_all.main()
                wsl.assert_called_once_with("Ubuntu")
                self.assertEqual(run.call_args_list, [
                    call(sys.executable, str(root / "scripts/package.py")),
                    call("wsl", "-d", "Ubuntu", "--cd", "/mnt/c/project", "--exec", "python3", "scripts/package.py"),
                ])
                prepare.assert_not_called()
                dispatch.assert_not_called()
                publish.assert_not_called()

    def test_debug_windows_build_propagates_profile_to_native_and_wsl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            output = distribution_dir(root, "debug")
            for name in ("windows-x64", "linux-x64"):
                (output / name).mkdir(parents=True)
            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", ["build-all.py", "--debug"]), \
                    patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                    patch.object(build_all, "wsl_root", return_value="/mnt/c/project"), \
                    patch.object(build_all, "run") as run, patch.object(build_all, "prepare_release") as prepare, \
                    patch.object(build_all, "dispatch_and_wait") as dispatch, patch.object(build_all, "publish_release") as publish, \
                    contextlib.redirect_stdout(io.StringIO()) as stdout:
                build_all.main()
                self.assertEqual(run.call_args_list, [
                    call(sys.executable, str(root / "scripts/package.py"), "--debug"),
                    call("wsl", "-d", "Ubuntu", "--cd", "/mnt/c/project", "--exec", "python3", "scripts/package.py", "--debug"),
                ])
                self.assertIn(str(output), stdout.getvalue())
                prepare.assert_not_called()
                dispatch.assert_not_called()
                publish.assert_not_called()

    def test_debug_cross_build_propagates_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            (distribution_dir(root, "debug") / "linux-x64").mkdir(parents=True)
            args = ["build-all.py", "--local", "--debug", "--platforms", "linux-x64", "--linux-builder", "cross"]
            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", args), \
                    patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                    patch.object(build_all, "wsl_root") as wsl, patch.object(build_all, "run") as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                build_all.main()
                wsl.assert_not_called()
                run.assert_called_once_with(sys.executable, str(root / "scripts/package.py"),
                                            "--target", "x86_64-unknown-linux-gnu", "--debug")

    def test_debug_publish_is_rejected_before_any_build(self):
        with patch.object(sys, "argv", ["build-all.py", "--debug", "--release"]), \
                patch.object(build_all, "host_platform_name") as host, \
                patch.object(build_all, "prepare_release") as prepare, patch.object(build_all, "run") as run, \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                build_all.main()
            self.assertEqual(exc.exception.code, 2)
            host.assert_not_called()
            prepare.assert_not_called()
            run.assert_not_called()

    def test_package_profiles_use_matching_binary_and_separate_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            target = "x86_64-unknown-linux-gnu"
            (root / "assets").mkdir()
            (root / "assets/materials.ron").write_text("fixture")
            for profile in ("debug", "release"):
                path = root / "target/package" / target / profile / package.BIN
                path.parent.mkdir(parents=True)
                path.write_bytes(self.linked_fixture(profile.encode(), "linux-x64"))
                self.fake_eos_build(path.parent, target)
            for profile in ("debug", "release"):
                args = ["package.py", "--target", target] + (["--debug"] if profile == "debug" else [])
                with patch.object(package, "ROOT", root), patch.object(sys, "argv", args), \
                        patch.object(package.platform, "system", return_value="Linux"), \
                        patch.object(package, "prepare_build_toolchain", return_value=["cargo"]), \
                        patch.object(package.shutil, "which", return_value="/usr/bin/strip"), \
                        patch.object(package.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
                    package.main()
                    cargo = run.call_args_list[0].args[0]
                    self.assertEqual("--release" in cargo, profile == "release")
                    self.assertEqual(run.call_count, 1 if profile == "debug" else 2)
                    if profile == "release":
                        self.assertIn("--strip-debug", run.call_args_list[1].args[0])
            for profile in ("debug", "release"):
                output = distribution_dir(root, profile)
                self.assertEqual((output / "linux-x64" / package.BIN).read_bytes(), self.linked_fixture(profile.encode(), "linux-x64"))
                archive = build_all.package_archive(output, "linux-x64")
                build_all.verified_archive(archive)
                with tarfile.open(archive) as tar:
                    self.assertEqual(tar.extractfile("voxel-industry-linux-x64/voxel-industry").read(), self.linked_fixture(profile.encode(), "linux-x64"))
                    self.assertEqual(tar.extractfile("voxel-industry-linux-x64/libEOSSDK-Linux-Shipping.so").read(),
                                     b"libEOSSDK-Linux-Shipping.so")
            self.assertEqual(release_tag(root), "v1.2.3")

    def test_windows_debug_package_keeps_eos_and_symbols(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            (root / "assets").mkdir()
            (root / "assets/materials.ron").write_text("fixture")
            path = root / "target/package" / package.EOS_TARGET / "debug"
            path.mkdir(parents=True)
            for name in (package.BIN + ".exe", package.EOS_DLL, "voxel_industry.pdb"):
                (path / name).write_bytes(name.encode())
            (path / (package.BIN + ".exe")).write_bytes(self.linked_fixture((package.BIN + ".exe").encode(), "windows-x64"))
            self.fake_eos_build(path, package.EOS_TARGET)
            args = ["package.py", "--debug", "--skip-build", "--target", package.EOS_TARGET]
            with patch.object(package, "ROOT", root), patch.object(sys, "argv", args), \
                    patch.object(package.platform, "system", return_value="Windows"), contextlib.redirect_stdout(io.StringIO()):
                package.main()
            output = distribution_dir(root, "debug")
            for name in (package.BIN + ".exe", package.EOS_DLL, "voxel_industry.pdb"):
                expected = self.linked_fixture(name.encode(), "windows-x64") if name.endswith(".exe") else name.encode()
                self.assertEqual((output / "windows-x64" / name).read_bytes(), expected)
            self.assertFalse(distribution_dir(root).exists())
            with patch.object(package, "ROOT", root), patch.object(sys, "argv", ["package.py", "--debug", "--archive-only", "windows-x64"]), \
                    contextlib.redirect_stdout(io.StringIO()):
                package.main()
            build_all.verified_archive(build_all.package_archive(output, "windows-x64"))

    def test_nonrelease_windows_mac_request_cannot_dispatch(self):
        with patch.object(sys, "argv", ["build-all.py", "--platforms", "macos-arm64"]), \
                patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                patch.object(build_all, "run") as run, patch.object(build_all, "dispatch_and_wait") as dispatch:
            with self.assertRaisesRegex(SystemExit, "or --release"):
                build_all.main()
            run.assert_not_called()
            dispatch.assert_not_called()

    def test_existing_release_rejected_before_wsl_or_any_build(self):
        for tag in ("v1.2.3", "1.2.3"):
            with self.subTest(tag=tag), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.versioned_output(root)
                with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", ["build-all.py", "--release"]), \
                        patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                        patch.object(build_all.shutil, "which", return_value="gh"), \
                        patch.object(build_all, "release_repository", return_value="owner/repo"), \
                        patch.object(build_all, "capture", return_value=tag), \
                        patch.object(build_all, "wsl_root") as wsl, patch.object(build_all, "run") as run, \
                        patch.object(build_all, "dispatch_and_wait") as dispatch:
                    with self.assertRaisesRegex(SystemExit, "already exists"):
                        build_all.main()
                    wsl.assert_not_called()
                    run.assert_not_called()
                    dispatch.assert_not_called()

    def test_release_api_failure_does_not_treat_version_as_free(self):
        with patch.object(build_all, "capture", side_effect=subprocess.CalledProcessError(1, ["gh"])):
            with self.assertRaises(subprocess.CalledProcessError):
                build_all.require_new_release("owner/repo", "v1.2.3")

    def test_release_repository_is_origin_not_default_gh_repository(self):
        for origin in ("https://github.com/owner/repo.git", "git@github.com:owner/repo.git",
                       "ssh://git@github.com/owner/repo", "https://github.com/owner/repo"):
            with self.subTest(origin=origin), patch.object(build_all, "capture", return_value=origin):
                self.assertEqual(build_all.release_repository(), "owner/repo")
        with patch.object(build_all, "capture", return_value="https://other.example/owner/repo"):
            with self.assertRaises(SystemExit):
                build_all.release_repository()

    def test_dirty_release_checkout_is_refused(self):
        with patch.object(build_all, "capture", return_value=" M tracked.py"):
            with self.assertRaisesRegex(SystemExit, "clean working tree"):
                build_all.require_release_checkout("a" * 40)

    def test_existing_tag_must_match_exact_commit(self):
        sha = "a" * 40
        tag_ref = "refs/tags/v1.2.3"
        with patch.object(build_all, "capture", return_value=f"tag-object {tag_ref}\n{sha} {tag_ref}^{{}}"):
            self.assertTrue(build_all.checked_existing_tag("v1.2.3", sha))
        with patch.object(build_all, "capture", return_value=f"{'b' * 40} {tag_ref}"):
            with self.assertRaisesRegex(SystemExit, "different commit"):
                build_all.checked_existing_tag("v1.2.3", sha)

    def test_release_builds_all_platforms_then_publishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = self.versioned_output(root)
            for name in build_all.PLATFORMS:
                (output / name).mkdir(parents=True)
            self.fixture_release_assets(output)
            sha = "a" * 40
            events = []
            def record(name, result=None):
                def action(*args, **kwargs):
                    events.append(name)
                    return result
                return action
            def command(*args, **kwargs):
                events.append("download" if args[:3] == ("gh", "run", "download") else "local-build")

            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", ["build-all.py", "--release"]), \
                    patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                    patch.object(build_all, "prepare_release", side_effect=record("preflight", ("owner/repo", "main", sha, "v1.2.3"))), \
                    patch.object(build_all, "wsl_root", side_effect=record("wsl", "/mnt/c/project")), \
                    patch.object(build_all, "require_release_checkout"), patch.object(build_all, "require_pushed_revision"), \
                    patch.object(build_all, "checked_existing_tag"), patch.object(build_all, "require_new_release", side_effect=record("duplicate-recheck")), \
                    patch.object(build_all, "run", side_effect=command), \
                    patch.object(build_all, "dispatch_and_wait", side_effect=record("dispatch", 42)) as dispatch, \
                    patch.object(build_all, "retain_download", side_effect=record("retain")), \
                    patch.object(build_all, "publish_release", side_effect=record("publish")) as publish, \
                    contextlib.redirect_stdout(io.StringIO()):
                build_all.main()
                self.assertEqual(events, ["preflight", "wsl", "local-build", "local-build", "duplicate-recheck",
                                          "dispatch", "download", "retain", "publish"])
                dispatch.assert_called_once_with("owner/repo", "main", sha, "v1.2.3", "release")
                publish.assert_called_once_with("owner/repo", "v1.2.3", sha)

    def test_dispatch_matches_unique_invocation_and_sha(self):
        sha = "a" * 40
        runs = [
            {"databaseId": 10, "event": "workflow_dispatch", "headSha": sha, "displayTitle": "macOS release package v1.2.3 (older)"},
            {"databaseId": 20, "event": "workflow_dispatch", "headSha": sha, "displayTitle": "macOS release package v1.2.3 (nonce)"},
        ]
        with patch.object(build_all.uuid, "uuid4") as uuid4, patch.object(build_all.time, "sleep"), \
                patch.object(build_all, "capture", return_value=json.dumps(runs)), patch.object(build_all, "run") as run:
            uuid4.return_value.hex = "nonce"
            self.assertEqual(build_all.dispatch_and_wait("owner/repo", "main", sha, "v1.2.3"), 20)
            run.assert_any_call("gh", "workflow", "run", "release.yml", "--repo", "owner/repo", "--ref", "main",
                                "-f", "release_tag=v1.2.3", "-f", f"expected_sha={sha}", "-f", "request_id=nonce", "-f", "profile=release")
            run.assert_any_call("gh", "run", "watch", "20", "--repo", "owner/repo", "--exit-status")

    def test_bad_local_package_blocks_remote_compilation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", ["build-all.py", "--release"]), \
                    patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                    patch.object(build_all, "prepare_release", return_value=("owner/repo", "main", "a" * 40, "v1.2.3")), \
                    patch.object(build_all, "wsl_root", return_value="/mnt/c/project"), \
                    patch.object(build_all, "run"), patch.object(build_all, "dispatch_and_wait") as dispatch:
                with self.assertRaisesRegex(SystemExit, "Missing or invalid package"):
                    build_all.main()
                dispatch.assert_not_called()

    def test_dispatch_ref_changed_rejected_before_watch(self):
        runs = [{"databaseId": 99, "event": "workflow_dispatch", "headSha": "b" * 40,
                 "displayTitle": "macOS release package v1.2.3 (nonce)"}]
        with patch.object(build_all.uuid, "uuid4") as uuid4, patch.object(build_all.time, "sleep"), \
                patch.object(build_all, "capture", return_value=json.dumps(runs)), patch.object(build_all, "run") as run:
            uuid4.return_value.hex = "nonce"
            with self.assertRaisesRegex(SystemExit, "remote branch changed"):
                build_all.dispatch_and_wait("owner/repo", "main", "a" * 40, "v1.2.3")
            self.assertEqual(run.call_count, 1)

    def fixture_release_assets(self, output):
        output.mkdir(parents=True, exist_ok=True)
        assets = []
        for name in build_all.PLATFORMS:
            archive = self.make_package(output, name, "release")
            checksum = archive.with_name(archive.name + ".sha256")
            assets.extend((archive, checksum))
        return assets

    def test_publish_release_requires_complete_verified_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = self.versioned_output(root)
            assets = self.fixture_release_assets(output)
            assets[-2].write_bytes(b"bad")
            with patch.object(build_all, "ROOT", root), patch.object(build_all, "run") as run:
                with self.assertRaisesRegex(SystemExit, "SHA-256 mismatch"):
                    build_all.publish_release("owner/repo", "v1.2.3", "a" * 40)
                run.assert_not_called()

    def test_publish_release_creates_version_tag_and_all_six_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = self.fixture_release_assets(self.versioned_output(root))
            sha = "a" * 40
            published = {"tagName": "v1.2.3", "isDraft": False, "assets": [{"name": p.name} for p in assets], "url": "https://example.test/release"}
            with patch.object(build_all, "ROOT", root), patch.object(build_all, "require_release_checkout"), \
                    patch.object(build_all, "require_new_release"), patch.object(build_all, "checked_existing_tag", return_value=False), \
                    patch.object(build_all, "run") as run, patch.object(build_all, "capture", return_value=json.dumps(published)), \
                    contextlib.redirect_stdout(io.StringIO()):
                build_all.publish_release("owner/repo", "v1.2.3", sha)
                self.assertEqual(run.call_args_list, [
                    call("gh", "api", "--method", "POST", "repos/owner/repo/git/refs", "-f", "ref=refs/tags/v1.2.3", "-f", f"sha={sha}"),
                    call("gh", "release", "create", "v1.2.3", *map(str, assets), "--repo", "owner/repo", "--verify-tag", "--title", "v1.2.3", "--generate-notes"),
                ])

    def test_manifest_version_selects_separate_output_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous = self.versioned_output(root, "1.2.3")
            previous.mkdir(parents=True)
            (previous / "keep").write_bytes(b"old release")
            self.versioned_output(root, "1.2.4")
            self.assertEqual(distribution_dir(root), root / "dist/v1.2.4-release")
            self.assertEqual((previous / "keep").read_bytes(), b"old release")

    def test_version_cannot_escape_distribution_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root, "../../elsewhere")
            with self.assertRaises(SystemExit):
                distribution_dir(root)

    def versioned_output(self, root, version="1.2.3"):
        (root / "Cargo.toml").write_text(f'[workspace.package]\nversion = "{version}"\n', encoding="utf-8")
        return root / "dist" / f"v{version}-release"

    def make_package(self, root, name, profile="release"):
        folder = root / name
        (folder / "assets").mkdir(parents=True, exist_ok=True)
        (folder / "assets" / "materials.ron").write_text("fixture", encoding="ascii")
        binary = folder / ("voxel-industry.exe" if name.startswith("windows-") else "voxel-industry")
        binary.write_bytes(self.linked_fixture(b"test executable", name))
        runtime = package.EOS_PACKAGES[name]
        (folder / runtime).write_bytes(runtime.encode())
        (folder / eos_sdk.NOTICE).write_text("EOS notice")
        (folder / package.PROFILE_FILE).write_bytes((profile + "\n").encode("ascii"))
        with contextlib.redirect_stdout(io.StringIO()):
            archive = package.archive_package(folder, name, profile)
        return archive

    def test_archive_rejects_missing_or_wrong_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("linux-x64", "linux-arm64", "macos-x64", "macos-arm64"):
                self.make_package(root, name)
                runtime = root / name / package.EOS_PACKAGES[name]
                runtime.unlink()
                with self.assertRaisesRegex(SystemExit, "EOS runtime not found"):
                    package.archive_package(root / name, name)
                runtime.write_bytes(b"incorrect")
                with self.assertRaisesRegex(SystemExit, "SHA-256 mismatch"):
                    package.archive_package(root / name, name)

    def test_offline_build_cannot_be_packaged_even_with_stale_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            target = "x86_64-unknown-linux-gnu"
            path = root / "target/package" / target / "debug"
            path.mkdir(parents=True)
            (path / package.BIN).write_bytes(b"offline")
            self.fake_eos_build(path, target)
            (path / "vi-eos-runtime.txt").unlink()
            with patch.object(package, "ROOT", root), patch.object(sys, "argv",
                    ["package.py", "--debug", "--skip-build", "--target", target]):
                with self.assertRaisesRegex(SystemExit, "EOS-enabled build not found"):
                    package.main()
                self.fake_eos_build(path, target)
                with self.assertRaisesRegex(SystemExit, "lacks EOS runtime linkage"):
                    package.main()

    def test_wsl_propagates_only_requested_eos_variables(self):
        with patch.dict(os.environ, {"WSLENV": "OTHER/p",
                        "VI_EOS_SDK": r"C:\EOS\SDK",
                        "VI_EOS_SDK_ARCHIVE": r"D:\EOS\EOS-SDK.zip",
                        "VI_EOS_CLIENT_ID": "fixture",
                        "VI_EOS_CLIENT_SECRET": "fixture"}, clear=True):
            build_all.propagate_wsl_eos_environment()
            build_all.propagate_wsl_eos_environment()
            entries = os.environ["WSLENV"].split(":")
            self.assertEqual(set(entries), {"OTHER/p", "VI_EOS_SDK/p", "VI_EOS_SDK_ARCHIVE/p", "VI_EOS_CLIENT_ID", "VI_EOS_CLIENT_SECRET"})
            self.assertEqual(len(entries), 5)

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
            self.assertEqual((output / "macos-arm64/voxel-industry").read_bytes(), self.linked_fixture(b"test executable", "macos-arm64"))

    def test_debug_mac_archive_stays_separate_and_rejects_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            release_output = self.versioned_output(root)
            debug_output = distribution_dir(root, "debug")
            release_output.mkdir(parents=True)
            (release_output / "keep").write_text("release")
            download = root / "debug-download"
            download.mkdir()
            archive = self.make_package(download, "macos-arm64", "debug")
            with patch.object(build_all, "ROOT", root):
                build_all.retain_download(download, "macos-arm64", "debug")
                with self.assertRaisesRegex(SystemExit, "Package profile mismatch"):
                    build_all.retain_download(download, "macos-arm64", "release")
            self.assertEqual((debug_output / "macos-arm64" / package.PROFILE_FILE).read_text(), "debug\n")
            self.assertTrue((debug_output / archive.name).is_file())
            self.assertTrue((release_output / "keep").is_file())
            self.assertFalse((release_output / archive.name).exists())

    def test_remote_mac_debug_requires_explicit_platform_and_never_publishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            sha = "a" * 40
            (distribution_dir(root, "debug") / "macos-arm64").mkdir(parents=True)
            args = ["build-all.py", "--debug", "--platforms", "macos-arm64"]
            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", args), \
                    patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                    patch.object(build_all, "prepare_remote_debug", return_value=("owner/repo", "main", sha, "v1.2.3")), \
                    patch.object(build_all, "require_release_checkout"), patch.object(build_all, "require_pushed_revision"), \
                    patch.object(build_all, "run") as run, patch.object(build_all, "dispatch_and_wait", return_value=42) as dispatch, \
                    patch.object(build_all, "retain_download") as retain, patch.object(build_all, "publish_release") as publish, \
                    patch.object(build_all, "require_new_release") as duplicate, contextlib.redirect_stdout(io.StringIO()):
                build_all.main()
                dispatch.assert_called_once_with("owner/repo", "main", sha, "v1.2.3", "debug")
                self.assertEqual(run.call_args.args[0:7], ("gh", "run", "download", "42", "--repo", "owner/repo", "--name"))
                self.assertEqual(run.call_args.args[7], "voxel-industry-macos-arm64-debug")
                self.assertEqual(retain.call_args.args[1:], ("macos-arm64", "debug"))
                publish.assert_not_called()
                duplicate.assert_not_called()
            with patch.object(sys, "argv", args + ["--local"]), patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                    patch.object(build_all, "prepare_remote_debug") as prepare, self.assertRaises(SystemExit):
                build_all.main()
            prepare.assert_not_called()

    def test_remote_mac_debug_matches_only_debug_run(self):
        sha = "a" * 40
        runs = [
            {"databaseId": 10, "event": "workflow_dispatch", "headSha": sha, "displayTitle": "macOS release package v1.2.3 (nonce)"},
            {"databaseId": 20, "event": "workflow_dispatch", "headSha": sha, "displayTitle": "macOS debug package v1.2.3 (nonce)"},
        ]
        with patch.object(build_all.uuid, "uuid4") as uuid4, patch.object(build_all.time, "sleep"), \
                patch.object(build_all, "capture", return_value=json.dumps(runs)), patch.object(build_all, "run") as run:
            uuid4.return_value.hex = "nonce"
            self.assertEqual(build_all.dispatch_and_wait("owner/repo", "main", sha, "v1.2.3", "debug"), 20)
            self.assertIn("profile=debug", run.call_args_list[0].args)

    def test_macos_package_invokes_matching_cargo_profile_and_retains_debug_symbols(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            (root / "assets").mkdir()
            (root / "assets/materials.ron").write_text("fixture")
            target = "aarch64-apple-darwin"
            for profile in ("debug", "release"):
                path = root / "target/package" / target / profile
                path.mkdir(parents=True)
                (path / package.BIN).write_bytes(self.linked_fixture(profile.encode(), "macos-arm64"))
                self.fake_eos_build(path, target)
                if profile == "debug":
                    dsym = path / (package.BIN + ".dSYM")
                    dsym.mkdir()
                    (dsym / "symbols").write_text("fixture")
                args = ["package.py", "--target", target] + (["--debug"] if profile == "debug" else [])
                with patch.object(package, "ROOT", root), patch.object(sys, "argv", args), \
                        patch.object(package.platform, "system", return_value="Darwin"), \
                        patch.object(package, "prepare_build_toolchain", return_value=["cargo"]), \
                        patch.object(package.subprocess, "run") as run, \
                        patch.object(package.subprocess, "check_output", side_effect=["arm64", "x86_64 arm64"]), \
                        contextlib.redirect_stdout(io.StringIO()):
                    package.main()
                    self.assertEqual("--release" in run.call_args_list[0].args[0], profile == "release")
                result = distribution_dir(root, profile) / "macos-arm64"
                self.assertEqual((result / package.PROFILE_FILE).read_text(), profile + "\n")
                self.assertEqual((result / (package.BIN + ".dSYM")).is_dir(), profile == "debug")

    def test_native_macos_debug_never_dispatches_ci(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.versioned_output(root)
            (distribution_dir(root, "debug") / "macos-arm64").mkdir(parents=True)
            with patch.object(build_all, "ROOT", root), patch.object(sys, "argv", ["build-all.py", "--debug"]), \
                    patch.object(build_all, "host_platform_name", return_value="macos-arm64"), \
                    patch.object(build_all, "run") as run, patch.object(build_all, "dispatch_and_wait") as dispatch, \
                    contextlib.redirect_stdout(io.StringIO()):
                build_all.main()
                run.assert_called_once_with(sys.executable, str(root / "scripts/package.py"), "--debug")
                dispatch.assert_not_called()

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

    def test_rustup_selects_compatible_active_toolchain_not_path_cargo(self):
        def command(args, **kwargs):
            if args[1:3] == ["show", "active-toolchain"]:
                return subprocess.CompletedProcess(args, 0, "stable-x86_64-unknown-linux-gnu (default)\n", "")
            if args[1:] == ["run", "stable-x86_64-unknown-linux-gnu", "rustc", "--version"]:
                return subprocess.CompletedProcess(args, 0, "rustc 1.100.1 (hash date)\n", "")
            self.fail(f"Unexpected command: {args}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Cargo.toml").write_text('[workspace.package]\nrust-version = "1.97.1"\n')
            with patch.object(package, "ROOT", root), patch.object(package.shutil, "which", return_value="/home/test/.cargo/bin/rustup"), \
                    patch.object(package.subprocess, "run", side_effect=command):
                self.assertEqual(package.select_rust_toolchain(),
                                 ("/home/test/.cargo/bin/rustup", "stable-x86_64-unknown-linux-gnu"))

    def test_old_wsl_rust_installs_required_version_without_changing_default(self):
        installed = False
        rustup = "/home/test/.cargo/bin/rustup"

        def command(args, **kwargs):
            nonlocal installed
            if args[1:3] == ["show", "active-toolchain"]:
                return subprocess.CompletedProcess(args, 0, "stable (default)\n", "")
            if args[1:] == ["run", "stable", "rustc", "--version"]:
                return subprocess.CompletedProcess(args, 0, "rustc 1.93.1 (hash date)\n", "")
            if args[1:] == ["run", "1.97.1", "rustc", "--version"]:
                return subprocess.CompletedProcess(args, 0 if installed else 1,
                                                   "rustc 1.97.1 (hash date)\n" if installed else "", "")
            if args[1:] == ["toolchain", "install", "1.97.1", "--profile", "minimal"]:
                installed = True
                return subprocess.CompletedProcess(args, 0)
            if args[1:] == ["target", "add", "--toolchain", "1.97.1", "x86_64-unknown-linux-gnu"]:
                self.assertTrue(installed)
                return subprocess.CompletedProcess(args, 0)
            self.fail(f"Unexpected command: {args}")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Cargo.toml").write_text('[workspace.package]\nrust-version = "1.97.1"\n')
            with patch.object(package, "ROOT", root), patch.object(package.shutil, "which", return_value=rustup), \
                    patch.object(package.subprocess, "run", side_effect=command), \
                    patch.object(package, "require_linux_audio_development_files"):
                self.assertEqual(package.prepare_build_toolchain("x86_64-unknown-linux-gnu", "Linux"),
                                 [rustup, "run", "1.97.1", "cargo"])
                self.assertTrue(installed)
                # Subsequent builds reuse the already-installed minimum toolchain.
                self.assertEqual(package.select_rust_toolchain(), (rustup, "1.97.1"))

    def test_wsl_prepares_toolchain_before_build(self):
        with patch.object(build_all.shutil, "which", return_value="wsl.exe"), \
                patch.object(build_all, "capture", return_value="/mnt/c/project"), \
                patch.object(build_all, "run") as run:
            self.assertEqual(build_all.wsl_root("Ubuntu"), "/mnt/c/project")
            run.assert_any_call("wsl", "-d", "Ubuntu", "--cd", "/mnt/c/project", "--exec",
                                "python3", "scripts/package.py", "--check-toolchain")


class EosSdkTests(unittest.TestCase):
    def test_pinned_archive_extraction_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "sdk.zip"
            header = "".join(f"#define EOS_{part}_VERSION {value}\n"
                             for part, value in zip(("MAJOR", "MINOR", "PATCH", "HOTFIX"),
                                                    eos_sdk.VERSION.split(".")))
            with zipfile.ZipFile(archive, "w") as out:
                out.writestr("SDK/Include/eos_version.h", header)
                out.writestr("SDK/Include/eos_sdk.h", "//fixture")
                for name in eos_sdk.RUNTIME_SHA256:
                    out.writestr("SDK/Bin/" + name, name)
                out.writestr("SDK/Lib/" + eos_sdk.IMPORT_LIB, "import lib")
                out.writestr("ThirdPartyNotices/" + eos_sdk.NOTICE, "notice")
                out.writestr("Samples/unused.txt", "unused")
            hashes = {name: hashlib.sha256(name.encode()).hexdigest() for name in eos_sdk.RUNTIME_SHA256}
            with patch.object(eos_sdk, "ARCHIVE_SHA256", eos_sdk.sha256(archive)), \
                    patch.dict(eos_sdk.RUNTIME_SHA256, hashes, clear=True):
                with patch.dict(os.environ, {"VI_EOS_SDK": str(root / "obsolete"),
                                             "VI_EOS_SDK_ARCHIVE": str(archive)}, clear=True), \
                        patch.object(eos_sdk, "download_archive") as download:
                    destination = eos_sdk.resolve_sdk(root, "x86_64-pc-windows-msvc")
                    self.assertEqual(destination, root / "target/eos-sdk" / eos_sdk.VERSION / "SDK")
                    self.assertEqual(eos_sdk.resolve_sdk(root, "aarch64-apple-darwin"), destination)
                    download.assert_not_called()
                with patch.dict(os.environ, {"VI_EOS_SDK": str(destination.parent)}, clear=True), \
                        patch.object(eos_sdk, "download_archive") as download:
                    self.assertEqual(eos_sdk.resolve_sdk(root, "x86_64-unknown-linux-gnu"), destination)
                    download.assert_not_called()
                self.assertTrue(all(eos_sdk.validate_sdk(destination, target) for target in eos_sdk.RUNTIMES))
                self.assertFalse((destination / "Samples").exists())
                self.assertEqual(eos_sdk.notice_path(destination).read_text(), "notice")
                (destination / "Bin" / package.EOS_PACKAGES["linux-x64"]).write_bytes(b"tamper")
                self.assertFalse(eos_sdk.validate_sdk(destination, "x86_64-unknown-linux-gnu"))
                self.assertIn("SHA-256 differs", eos_sdk.sdk_problem(destination, "x86_64-unknown-linux-gnu"))
                archive.write_bytes(b"tamper")
                with self.assertRaisesRegex(SystemExit, "SHA-256 mismatch"):
                    eos_sdk.install_archive(archive, destination)

    def test_redirect_failure_falls_back_to_curl_and_verifies_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "download.zip"
            data = b"official pinned fixture"
            def curl(*args, **kwargs):
                command = args[0]
                self.assertIn("--location", command)
                self.assertIn("--max-redirs", command)
                self.assertEqual(command[-1], eos_sdk.URL)
                archive.write_bytes(data)
            with patch.object(eos_sdk.urllib.request, "build_opener") as opener, \
                    patch.object(eos_sdk.shutil, "which", return_value="curl"), \
                    patch.object(eos_sdk.subprocess, "run", side_effect=curl) as run, \
                    patch.object(eos_sdk, "ARCHIVE_SHA256", hashlib.sha256(data).hexdigest()):
                opener.return_value.open.side_effect = urllib.error.HTTPError(eos_sdk.URL, 302, "redirect loop", {}, None)
                eos_sdk.download_archive(archive)
                self.assertEqual(archive.read_bytes(), data)
                run.assert_called_once()
                archive.unlink()
                with patch.object(eos_sdk, "ARCHIVE_SHA256", "0" * 64):
                    with self.assertRaisesRegex(SystemExit, "did not match the official ZIP SHA-256"):
                        eos_sdk.download_archive(archive)

    def test_local_downloads_only_accept_pinned_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            downloads = root / "Downloads"
            downloads.mkdir()
            wrong = downloads / "EOS-SDK-old.zip"
            wrong.write_bytes(b"wrong")
            correct = downloads / "EOS-SDK-1.20.1.3.zip"
            correct.write_bytes(b"right")
            with patch.dict(os.environ, {}, clear=True), patch.object(Path, "home", return_value=root), \
                    patch.object(eos_sdk, "ARCHIVE_SIZE", 5), \
                    patch.object(eos_sdk, "ARCHIVE_SHA256", eos_sdk.sha256(correct)):
                self.assertEqual(eos_sdk.local_archive(), correct)
                correct.unlink()
                self.assertIsNone(eos_sdk.local_archive())

    def test_credentials_fail_before_remote_compilation(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(build_all, "capture") as capture:
            with self.assertRaisesRegex(SystemExit, "restricted game-client credentials"):
                build_all.require_release_eos("owner/repo")
            capture.assert_not_called()
        config = {name: "fixture" for name in eos_sdk.CREDENTIALS}
        with patch.dict(os.environ, config, clear=True), patch.object(build_all, "capture", return_value="[]"):
            with self.assertRaisesRegex(SystemExit, "GitHub Actions secrets"):
                build_all.require_release_eos("owner/repo")
        names = json.dumps([{"name": name} for name in config])
        with patch.dict(os.environ, config, clear=True), patch.object(build_all, "capture", return_value=names):
            build_all.require_release_eos("owner/repo")


if __name__ == "__main__":
    unittest.main()
