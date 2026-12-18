"""Local packaging checks without compilers, network access or CI dispatch."""
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import subprocess
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import call, patch

import package
from distribution import distribution_dir

spec = importlib.util.spec_from_file_location("build_all", Path(__file__).with_name("build-all.py"))
build_all = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_all)


class PackagingTests(unittest.TestCase):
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

    def test_nonrelease_windows_mac_request_cannot_dispatch(self):
        with patch.object(sys, "argv", ["build-all.py", "--platforms", "macos-arm64"]), \
                patch.object(build_all, "host_platform_name", return_value="windows-x64"), \
                patch.object(build_all, "run") as run, patch.object(build_all, "dispatch_and_wait") as dispatch:
            with self.assertRaisesRegex(SystemExit, "use --release"):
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
                dispatch.assert_called_once_with("owner/repo", "main", sha, "v1.2.3")
                publish.assert_called_once_with("owner/repo", "v1.2.3", sha)

    def test_dispatch_matches_unique_invocation_and_sha(self):
        sha = "a" * 40
        runs = [
            {"databaseId": 10, "event": "workflow_dispatch", "headSha": sha, "displayTitle": "macOS package v1.2.3 (older)"},
            {"databaseId": 20, "event": "workflow_dispatch", "headSha": sha, "displayTitle": "macOS package v1.2.3 (nonce)"},
        ]
        with patch.object(build_all.uuid, "uuid4") as uuid4, patch.object(build_all.time, "sleep"), \
                patch.object(build_all, "capture", return_value=json.dumps(runs)), patch.object(build_all, "run") as run:
            uuid4.return_value.hex = "nonce"
            self.assertEqual(build_all.dispatch_and_wait("owner/repo", "main", sha, "v1.2.3"), 20)
            run.assert_any_call("gh", "workflow", "run", "release.yml", "--repo", "owner/repo", "--ref", "main",
                                "-f", "release_tag=v1.2.3", "-f", f"expected_sha={sha}", "-f", "request_id=nonce")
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
                 "displayTitle": "macOS package v1.2.3 (nonce)"}]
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
            archive = build_all.package_archive(output, name)
            archive.write_bytes(name.encode("ascii"))
            checksum = archive.with_name(archive.name + ".sha256")
            checksum.write_text(f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}\n", encoding="ascii")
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


if __name__ == "__main__":
    unittest.main()
