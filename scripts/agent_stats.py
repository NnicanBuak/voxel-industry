"""Per-session statistics from Claude Code logs (~/.claude/projects/*/<session>.jsonl).

Compares agent sessions by style group (caveman vs base) on tokens, steps, time,
exploration calls and peak context. Assistant records repeat one API message per content
block, so usage is counted once per message id.

Usage:
  python scripts/agent_stats.py                    # agents of this project, table + group summary
  python scripts/agent_stats.py --all              # include the lead (non-worktree) sessions
  python scripts/agent_stats.py --since 2026-11-01 --csv out.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

PROJECTS = Path.home() / ".claude" / "projects"
# Gaps longer than this (seconds) count as idle and are excluded from active time.
IDLE_GAP_S = 300
EXPLORE_TOOLS = {"Read", "Grep", "Glob", "LS", "NotebookRead"}
# Shell commands whose first word marks them as read-only exploration.
EXPLORE_SHELL = (
    "cat", "head", "tail", "ls", "find", "grep", "rg", "wc", "tree", "sed -n",
    "git log", "git show", "git diff", "git status", "git grep", "git blame", "git branch",
    "get-content", "select-string", "get-childitem", "gci", "dir", "type",
)
REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)
WORKTREE_MARKERS =("--claude-worktrees-", "--git-wt-")


def parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def is_explore_shell(command: str) -> bool:
    cmd = command.strip().lower()
    while cmd.startswith("cd ") and "&&" in cmd:
        cmd = cmd.split("&&", 1)[1].strip()
    return cmd.startswith(EXPLORE_SHELL)


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


def analyze(path: Path) -> dict | None:
    name = ""
    timestamps: list[datetime] = []
    seen_msgs: set[str] = set()
    usage = {"in": 0, "cache_w": 0, "cache_r": 0, "out": 0}
    max_ctx = 0
    ctx0 = None
    calls = 0
    tools = 0
    explore = 0
    edits = 0
    prompts = 0
    brief_chars = 0
    caveman = False
    model = ""

    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = rec.get("type")
            if kind in ("agent-name", "custom-title"):
                name = rec.get("agentName") or rec.get("customTitle") or name
                continue
            ts = parse_ts(rec.get("timestamp"))
            if ts and kind in ("user", "assistant"):
                timestamps.append(ts)
            msg = rec.get("message") or {}
            if kind == "user" and not rec.get("isSidechain"):
                content = msg.get("content")
                is_tool_result = isinstance(content, list) and any(
                    isinstance(b, dict) and b.get("type") == "tool_result" for b in content
                )
                text = REMINDER.sub("", text_of(content)).strip()
                if not is_tool_result and text and not rec.get("isMeta"):
                    prompts += 1
                    if prompts == 1:
                        brief_chars = len(text)
                    if "caveman" in text.lower():
                        caveman = True
            elif kind == "assistant":
                mid = msg.get("id")
                if mid and mid not in seen_msgs:
                    seen_msgs.add(mid)
                    calls += 1
                    model = msg.get("model") or model
                    u = msg.get("usage") or {}
                    usage["in"] += u.get("input_tokens", 0)
                    usage["cache_w"] += u.get("cache_creation_input_tokens", 0)
                    usage["cache_r"] += u.get("cache_read_input_tokens", 0)
                    usage["out"] += u.get("output_tokens", 0)
                    ctx = (u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
                           + u.get("cache_read_input_tokens", 0))
                    max_ctx = max(max_ctx, ctx)
                    if ctx0 is None and ctx:
                        ctx0 = ctx
                for block in msg.get("content") or []:
                    if not isinstance(block, dict) or block.get("type") != "tool_use":
                        continue
                    tools += 1
                    tname = block.get("name", "")
                    inp = block.get("input") or {}
                    if tname in EXPLORE_TOOLS:
                        explore += 1
                    elif tname in ("Bash", "PowerShell") and is_explore_shell(str(inp.get("command", ""))):
                        explore += 1
                    elif tname in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
                        edits += 1
                    if tname == "Skill" and "caveman" in str(inp.get("skill", "")).lower():
                        caveman = True

    if not calls or not timestamps:
        return None
    timestamps.sort()
    gaps = ((b - a).total_seconds() for a, b in zip(timestamps, timestamps[1:]))
    active = sum(g for g in gaps if g <= IDLE_GAP_S)
    total_tokens = usage["in"] + usage["cache_w"] + usage["cache_r"] + usage["out"]
    project = path.parent.name
    return {
        "session": path.stem[:8],
        "name": (name or "")[:48],
        "kind": "agent" if any(m in project for m in WORKTREE_MARKERS) else "lead",
        "group": "caveman" if caveman else "base",
        "model": model.replace("claude-", ""),
        "start": timestamps[0].strftime("%Y-%m-%d %H:%M"),
        "prompts": prompts,
        "brief_chars": brief_chars,
        "api_calls": calls,
        "tool_calls": tools,
        "explore": explore,
        "explore_pct": round(100 * explore / tools) if tools else 0,
        "edits": edits,
        "out_tok": usage["out"],
        "fresh_in_tok": usage["in"] + usage["cache_w"],
        "cache_r_tok": usage["cache_r"],
        "total_tok": total_tokens,
        "ctx0": ctx0 or 0,
        "max_ctx": max_ctx,
        "ctx_growth": max_ctx - (ctx0 or 0),
        "active_min": round(active / 60, 1),
        "wall_min": round((timestamps[-1] - timestamps[0]).total_seconds() / 60, 1),
    }


COLUMNS = ["session", "group", "kind", "start", "api_calls", "tool_calls", "explore", "explore_pct",
           "edits", "out_tok", "fresh_in_tok", "total_tok", "ctx0", "max_ctx", "active_min", "name"]
SUMMARY = ["api_calls", "tool_calls", "explore", "explore_pct", "edits", "out_tok", "fresh_in_tok",
           "total_tok", "max_ctx", "ctx_growth", "active_min"]


def fmt(v) -> str:
    if isinstance(v, int) and abs(v) >= 10_000:
        return f"{v / 1000:.0f}k"
    if isinstance(v, float):
        return f"{v:.1f}" if abs(v) < 10_000 else f"{v / 1000:.0f}k"
    return str(v)


def print_table(rows: list[dict], cols: list[str]) -> None:
    cells = [[fmt(r[c]) for c in cols] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) if cells else len(c) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default="voxel-industry", help="substring of the project log folder")
    ap.add_argument("--since", help="only sessions starting on/after YYYY-MM-DD")
    ap.add_argument("--all", action="store_true", help="include lead sessions (not in a worktree)")
    ap.add_argument("--min-calls", type=int, default=3, help="skip sessions with fewer API calls")
    ap.add_argument("--csv", help="also write rows to this CSV file")
    args = ap.parse_args()

    rows = []
    for folder in sorted(PROJECTS.glob(f"*{args.project}*")):
        for path in folder.glob("*.jsonl"):
            row = analyze(path)
            if not row or row["api_calls"] < args.min_calls:
                continue
            if not args.all and row["kind"] != "agent":
                continue
            if args.since and row["start"] < args.since:
                continue
            rows.append(row)
    rows.sort(key=lambda r: r["start"])
    if not rows:
        print("no sessions found", file=sys.stderr)
        return 1

    print_table(rows, COLUMNS)
    print("\nMedian per group (mean in parentheses):")
    groups = sorted({r["group"] for r in rows})
    summary = []
    for g in groups:
        sel = [r for r in rows if r["group"] == g]
        entry = {"group": f"{g} (n={len(sel)})"}
        for c in SUMMARY:
            vals = [r[c] for r in sel]
            med, mean = statistics.median(vals), statistics.fmean(vals)
            entry[c] = f"{fmt(round(med) if isinstance(med, float) and c != 'active_min' else med)} ({fmt(round(mean, 1))})"
        summary.append(entry)
    print_table(summary, ["group", *SUMMARY])
    if len(groups) == 2 and "base" in groups:
        other = next(g for g in groups if g != "base")
        print(f"\n{other} vs base, median change:")
        for c in SUMMARY:
            base = statistics.median(r[c] for r in rows if r["group"] == "base")
            test = statistics.median(r[c] for r in rows if r["group"] == other)
            if base:
                print(f"  {c:<13} {100 * (test - base) / base:+.0f}%")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
