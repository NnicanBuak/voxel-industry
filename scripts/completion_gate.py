"""Check acceptance ledger and candidate identity. This is not a semantic verifier."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ".codex/progress.json"
SHA = re.compile(r"[0-9a-f]{40,64}")
SNAPSHOT = re.compile(r"[0-9a-f]{64}")
TASK_STATES = {"in_progress", "implemented", "blocked", "verified", "done"}
CRITERION_STATES = {"pending", "failed", "passed"}
READY = {"verified", "done"}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def nonempty(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def matches(pattern, value) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def validate(data: dict, ready: bool = False) -> list[str]:
    errors = []
    if not isinstance(data, dict) or data.get("schema") != 1:
        return ["Invalid ledger schema"]
    if not isinstance(data.get("backlog"), list):
        errors.append("backlog must be a list")
    task = data.get("active")
    if task is None:
        return errors + (["No active task"] if ready else [])
    if not isinstance(task, dict):
        return errors + ["active must be an object or null"]
    for field in ("id", "goal"):
        if not nonempty(task.get(field)):
            errors.append(f"Missing task {field}")
    state = task.get("status")
    if not isinstance(state, str) or state not in TASK_STATES:
        return errors + ["Invalid task status"]
    if state == "blocked" and not nonempty(task.get("blocker")):
        errors.append("Blocked task requires a concrete blocker")
    if ready and state not in READY:
        errors.append(f"Task is {state}, not verified")
    criteria = task.get("criteria")
    if not isinstance(criteria, list) or not criteria:
        return errors + ["At least one mandatory criterion is required"]
    seen = set()
    for c in criteria:
        if not isinstance(c, dict):
            errors.append("Criterion must be an object")
            continue
        key = c.get("id")
        if not nonempty(key) or key in seen:
            errors.append("Missing or duplicate criterion ID")
            continue
        seen.add(key)
        if not nonempty(c.get("requirement")):
            errors.append(f"{key}: missing requirement")
        result = c.get("status")
        if not isinstance(result, str) or result not in CRITERION_STATES:
            errors.append(f"{key}: invalid status")
        evidence = c.get("evidence")
        if not isinstance(evidence, list) or not all(nonempty(e) for e in evidence):
            errors.append(f"{key}: evidence must be a list of nonempty references/results")
        elif result == "passed" and not evidence:
            errors.append(f"{key}: passed without evidence")
        if state in READY and result != "passed":
            errors.append(f"{key}: {result}; mandatory criteria cannot be deferred")
    if state in READY:
        if not matches(SHA, task.get("revision")):
            errors.append("Verified task requires candidate commit SHA")
        if not matches(SNAPSHOT, task.get("snapshot")):
            errors.append("Verified task requires candidate snapshot")
    return errors


def transition(previous: dict, current: dict, *, integrated: bool = False) -> list[str]:
    before, after = previous.get("active"), current.get("active")
    if not isinstance(before, dict):
        return []
    approved = (isinstance(after, dict) and nonempty(after.get("scope_change"))
                and after.get("scope_change") != before.get("scope_change"))
    if not isinstance(after, dict) or before.get("id") != after.get("id"):
        if integrated and before.get("status") in READY:
            return []
        if before.get("status") not in READY and approved:
            return []  # Human/verifier must confirm the recorded user approval.
        return ["Task cannot be replaced before integration without explicit user scope approval"]
    if approved:
        return []
    if before.get("goal") != after.get("goal"):
        return ["Task goal changed without recorded user scope approval"]
    old = {c["id"]: c["requirement"] for c in before["criteria"]}
    new = {c["id"]: c["requirement"] for c in after["criteria"]}
    return [f"{k}: mandatory criterion removed or changed" for k, v in old.items() if new.get(k) != v]


def review_history(previous: dict, revisions: list[dict]) -> tuple[list[str], list[int]]:
    """Check all committed ledger transitions, not only the final list of criteria."""
    errors = validate(previous)
    starts = []
    before = previous
    for i, current in enumerate(revisions):
        if errors:
            break
        errors.extend(validate(current))
        if errors:
            break
        errors.extend(transition(before, current, integrated=(i == 0)))
        old, new = before.get("active"), current.get("active")
        if isinstance(new, dict) and (not isinstance(old, dict) or new["id"] != old["id"]):
            starts.append(i)
            if new["status"] != "in_progress" or any(c["status"] != "pending" for c in new["criteria"]):
                errors.append("Commit the initial pending criteria before implementation")
        before = current
    return errors, starts


def snapshot() -> str:
    # Git blob identities bind evidence to exact committed bytes, not commit metadata.
    # Excluding only the ledger permits recording evidence without a circular hash.
    records = git("ls-tree", "-r", "-z", "HEAD").split(b"\0")
    selected = [r for r in records if r and r.split(b"\t", 1)[1] != LEDGER.encode()]
    return hashlib.sha256(b"\0".join(selected)).hexdigest()


def dirty_paths() -> set[str]:
    tracked = git("diff", "--name-only", "-z", "HEAD")
    untracked = git("ls-files", "-z", "--others", "--exclude-standard")
    return {p.decode("utf-8") for p in (tracked + untracked).split(b"\0") if p} - {LEDGER}


def read_base(ref: str) -> dict:
    try:
        return json.loads(git("show", f"{ref}:{LEDGER}"))
    except subprocess.CalledProcessError:
        # Only the initial adoption may have no ledger. The base ref must exist.
        git("rev-parse", "--verify", ref)
        if LEDGER.encode() in git("ls-tree", "-r", "--name-only", ref).splitlines():
            raise
        return {"schema": 1, "active": None, "backlog": []}


def code_changes(base: str, head: str = "HEAD") -> bool:
    names = git("diff", "--name-only", "-z", base, head).decode("utf-8").split("\0")
    return any(p.startswith(("crates/", "assets/", ".cargo/")) or p in {
        "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "rust-toolchain"
    } for p in names)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", action="store_true", help="Require every criterion and current snapshot")
    parser.add_argument("--snapshot", action="store_true", help="Print committed candidate fingerprint")
    parser.add_argument("--base", help="Check transition against a previously committed task")
    parser.add_argument("--pr-base", help="PR mode: require acceptance for changed code or any active task changed by this PR")
    args = parser.parse_args()
    if args.snapshot:
        dirty = dirty_paths()
        if dirty:
            print("Commit non-ledger changes first:", ", ".join(sorted(dirty)))
            return 1
        print(snapshot())
        return 0
    data = json.loads((ROOT / LEDGER).read_text(encoding="utf-8"))
    base_ref = args.pr_base or args.base
    before = read_base(base_ref) if base_ref else None
    active = data.get("active") if isinstance(data, dict) else None
    changed_code = bool(args.pr_base and code_changes(args.pr_base))
    ready = args.ready or bool(args.pr_base and (
        changed_code or (active is not None and (active != before.get("active")
                         or active.get("status") not in READY))
    ))
    errors = validate(data, ready)
    if not errors and before:
        if args.pr_base:
            commits = git("rev-list", "--first-parent", "--reverse", f"{args.pr_base}..HEAD", "--", LEDGER).decode().splitlines()
            history = [read_base(commit) for commit in commits]
            # Include a final comparison if HEAD does not touch the ledger.
            if not history or history[-1] != data:
                history.append(data)
            history_errors, starts = review_history(before, history)
            errors.extend(history_errors)
            if changed_code and not errors:
                if starts and starts[0] < len(commits):
                    if code_changes(args.pr_base, commits[starts[0]]):
                        errors.append("Commit initial criteria before any runtime code changes")
                elif not isinstance(before.get("active"), dict) or before["active"]["status"] in READY:
                    errors.append("Code changes require a newly committed task definition")
        else:
            previous_errors = validate(before)
            errors.extend(previous_errors or transition(before, data, integrated=True))
    if not errors and ready:
        dirty = dirty_paths()
        if dirty:
            errors.append("Uncommitted non-ledger files: " + ", ".join(sorted(dirty)))
        if active["snapshot"] != snapshot():
            errors.append("Candidate changed since verification; re-verify against a new snapshot")
    if errors:
        print("Completion gate FAILED:\n" + "\n".join(errors))
        return 1
    if isinstance(active, dict):
        count = sum(c["status"] == "passed" for c in active["criteria"])
        print(f'{active["id"]}: {count}/{len(active["criteria"])} criteria; {active["status"]}')
    else:
        print("Completion ledger valid; no active task")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
