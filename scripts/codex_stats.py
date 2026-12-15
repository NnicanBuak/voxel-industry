"""Report local Codex usage without printing prompts or tool outputs."""

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

from agent_stats import IDLE_GAP_S, parse_ts


READ = re.compile(r"^(?:rg|Get-Content|Get-ChildItem|Select-String|cat|head|tail|ls)\b|^git (?:log|show|diff|status|grep)\b", re.I)
EDIT = re.compile(r"\b(?:Set-Content|Add-Content|Out-File|apply_patch|write_text|write_bytes)\b", re.I)


def analyze(path, project):
    with path.open(encoding="utf-8", errors="replace") as stream:
        try:
            meta = json.loads(next(stream))
        except (StopIteration, json.JSONDecodeError):
            return None
        if meta.get("type") != "session_meta":
            return None
        session = meta["payload"]
        if project.casefold() not in session.get("cwd", "").casefold():
            return None
        source = session.get("source")
        role = "agent" if isinstance(source, dict) else "lead"
        responses = {}
        samples = []
        prior_total = None
        models = set()
        compactions = tools = reads = 0
        first_edit = None
        for line in stream:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = record.get("type")
            payload = record.get("payload") or {}
            item = payload.get("type")
            if kind == "token_usage_record" and payload.get("response_id"):
                responses[payload["response_id"]] = (record["timestamp"], payload["usage"])
            elif kind == "event_msg" and item == "token_count" and payload.get("info"):
                info = payload["info"]
                total = info["total_token_usage"]["total_tokens"]
                if total != prior_total:
                    samples.append((record["timestamp"], info["last_token_usage"]))
                    prior_total = total
            elif kind == "turn_context" and payload.get("model"):
                models.add(payload["model"])
            elif kind == "compacted":
                compactions += 1
            elif kind == "response_item" and item in {"function_call", "custom_tool_call"}:
                tools += 1
                if first_edit is not None:
                    continue
                command = payload.get("arguments") or payload.get("input") or ""
                if item == "function_call":
                    try:
                        command = json.loads(command).get("cmd", "")
                    except (ValueError, AttributeError):
                        command = ""
                if payload.get("name") == "apply_patch" or EDIT.search(command):
                    first_edit = tools - 1
                elif READ.match(command.lstrip()) or any(
                    READ.match(match) for match in re.findall(r'cmd\s*:\s*["\x27]([^"\x27]+)', command)
                ):
                    reads += 1

    calls = sorted(responses.values() if responses else samples, key=lambda call: call[0])
    times = [parse_ts(timestamp) for timestamp, _ in calls]
    inputs = [usage.get("input_tokens", 0) for _, usage in calls]
    cached = sum(usage.get("cached_input_tokens", 0) for _, usage in calls)
    gaps = [(right - left).total_seconds() for left, right in zip(times, times[1:])]
    return {
        "session": session.get("id", path.stem),
        "start": session.get("timestamp", meta.get("timestamp", "")),
        "role": "review" if "codex-auto-review" in models else role,
        "models": ",".join(sorted(models)),
        "responses": len(calls),
        "tool_calls": tools,
        "calls_before_edit": first_edit,
        "read_calls_before_edit": reads,
        "input": sum(inputs),
        "uncached": sum(inputs) - cached,
        "cached": cached,
        "output": sum(usage.get("output_tokens", 0) for _, usage in calls),
        "median_input": int(statistics.median(inputs)) if inputs else 0,
        "peak_input": max(inputs, default=0),
        "compactions": compactions,
        "wall_min": round(sum(gaps) / 60, 1),
        "active_min": round(sum(gap for gap in gaps if gap <= IDLE_GAP_S) / 60, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=Path.home() / ".codex" / "sessions")
    parser.add_argument("--project", default="voxel-industry", help="working directory substring")
    parser.add_argument("--since", help="include sessions started on or after YYYY-MM-DD")
    parser.add_argument("--csv", type=Path, help="write the report to this file")
    args = parser.parse_args()
    rows = []
    for path in sorted(args.logs.rglob("rollout-*.jsonl")):
        if args.since and path.name[8:18] < args.since:
            continue
        row = analyze(path, args.project)
        if row:
            rows.append(row)
    if not rows:
        parser.exit(1, "No matching Codex sessions found.\n")
    stream = args.csv.open("w", newline="", encoding="utf-8") if args.csv else sys.stdout
    try:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.csv:
            stream.close()


if __name__ == "__main__":
    main()
