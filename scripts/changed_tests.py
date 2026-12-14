"""Run only the tests affected by local changes.

Maps changed files (vs a base ref, plus staged, unstaged and untracked files) to
workspace crates, adds every crate that depends on them, and runs a single
`cargo test -p ...` so the build is shared. Output is filtered to failures and
summaries unless --verbose is given.

    python scripts/changed_tests.py               # changes vs HEAD
    python scripts/changed_tests.py --base main   # whole branch vs main
    python scripts/changed_tests.py --dry-run     # print the plan only
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATES_DIR = ROOT / "crates"
# Files that can change any crate's behaviour or build.
GLOBAL_FILES = {"Cargo.toml", "Cargo.lock", "rust-toolchain.toml", ".cargo/config.toml"}
# Player-editable data read by these crates' tests.
ASSET_CRATES = {"vi_core", "vi_machines", "vi_game"}
SUMMARY = re.compile(r"^(Ran \d+ test|OK|FAILED \(|ERROR:|FAIL:|test result:|error(\[|:)|failures:|---- .* stdout ----|thread '.*' panicked|\s+Running |warning: unused)")


def git_lines(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def changed_files(base: str) -> set[str]:
    files = set(git_lines("diff", "--name-only", base))
    files |= set(git_lines("diff", "--name-only", "--cached"))
    files |= set(git_lines("ls-files", "--others", "--exclude-standard"))
    return {f.replace("\\", "/") for f in files}


def crate_graph() -> dict[str, set[str]]:
    """Crate name -> workspace crates it depends on (normal, dev and build)."""
    graph: dict[str, set[str]] = {}
    for manifest in sorted(CRATES_DIR.glob("*/Cargo.toml")):
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        name = data["package"]["name"]
        deps: set[str] = set()
        sections = [data.get(k, {}) for k in ("dependencies", "dev-dependencies", "build-dependencies")]
        for target in data.get("target", {}).values():
            sections += [target.get(k, {}) for k in ("dependencies", "dev-dependencies", "build-dependencies")]
        for section in sections:
            deps |= {d for d in section if d.startswith("vi_")}
        graph[name] = deps
    return graph


def dir_to_crate() -> dict[str, str]:
    mapping = {}
    for manifest in CRATES_DIR.glob("*/Cargo.toml"):
        name = tomllib.loads(manifest.read_text(encoding="utf-8"))["package"]["name"]
        mapping[manifest.parent.name] = name
    return mapping


def plan(files: set[str], graph: dict[str, set[str]], dirs: dict[str, str]) -> tuple[set[str], bool]:
    """Return (crates to test, run python tests)."""
    direct: set[str] = set()
    python = False
    for f in files:
        if f in GLOBAL_FILES:
            return set(graph), True
        parts = f.split("/")
        if parts[0] == "crates" and len(parts) > 1 and parts[1] in dirs:
            direct.add(dirs[parts[1]])
        elif parts[0] == "assets":
            direct |= ASSET_CRATES & set(graph)
        elif parts[0] == "scripts" and f.endswith(".py"):
            python = True
        elif f == "AGENTS.md" or f.startswith(".codex/") or (f.startswith("docs/") and f.endswith(".md")):
            python = True  # the code map check lives in scripts/
    affected = set(direct)
    grew = True
    while grew:
        grew = False
        for crate, deps in graph.items():
            if crate not in affected and deps & affected:
                affected.add(crate)
                grew = True
    return affected, python


def run(cmd: list[str], verbose: bool) -> int:
    print("$", " ".join(cmd), flush=True)
    if verbose:
        return subprocess.run(cmd, cwd=ROOT).returncode
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    tail: list[str] = []
    for line in proc.stdout:
        tail = (tail + [line])[-40:]
        if SUMMARY.search(line):
            sys.stdout.write(line)
    code = proc.wait()
    if code != 0:
        print("--- last 40 lines ---")
        sys.stdout.writelines(tail)
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="HEAD", help="git ref to diff against (default: HEAD)")
    parser.add_argument("--dry-run", action="store_true", help="print affected crates and commands only")
    parser.add_argument("--verbose", action="store_true", help="show full cargo output")
    parser.add_argument("cargo_args", nargs="*", help="extra args after --, e.g. -- --test-threads 4")
    args = parser.parse_args()

    files = changed_files(args.base)
    crates, python = plan(files, crate_graph(), dir_to_crate())
    print(f"changed files: {len(files)}; crates: {', '.join(sorted(crates)) or '-'}; python: {python}")
    commands = [[sys.executable, "scripts/generate_code_map.py", "--check"],
                [sys.executable, "scripts/completion_gate.py"]]
    if crates:
        cmd = ["cargo", "test", "-q"]
        for crate in sorted(crates):
            cmd += ["-p", crate]
        if args.cargo_args:
            cmd += ["--", *args.cargo_args]
        commands.append(cmd)
    if python:
        commands.append([sys.executable, "-m", "unittest", "discover", "-s", "scripts", "-q"])
    if args.dry_run or not commands:
        for cmd in commands:
            print("$", " ".join(cmd))
        return 0
    for cmd in commands:
        code = run(cmd, args.verbose)
        if code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
