#!/usr/bin/env python3
"""Compares FPS with profiling off, F3 and benchmark on the same scenario.

Runs `voxel-industry --bench-frames` (or `--bench-render`) once per mode and repeat, interleaved so that thermal drift
hits every mode alike, and prints the medians. Records go to a temporary folder, never into the
repository. Requires a debug/dev build (`cargo build -p vi_game`): the benchmark flags are
compiled out of release builds.

    python scripts/bench_profiling.py --scenario many-models --frames 400 --repeats 3 -- --radius 512
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

MODES = ["off", "f3", "benchmark"]
ROOT = Path(__file__).resolve().parent.parent


def run(exe, kind, scenario, mode, frames, size, extra, out):
    command = [str(exe), f"--bench-{kind}", str(frames), "--size", size, "--bench-scenario", scenario,
               "--profiling", mode, "--bench-out", str(out), *extra]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0 or not out.exists():
        sys.exit(f"run failed ({' '.join(command)}):\n{result.stderr[-2000:]}")
    return json.loads(out.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default="static-world")
    parser.add_argument("--kind", choices=["frames", "render"], default="frames",
                        help="frames: frame loop with simulation; render: frozen snapshot, GPU-bound")
    parser.add_argument("--frames", type=int, default=400)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--size", default="1280x720")
    parser.add_argument("--exe", default=str(ROOT / "target" / "debug" / "voxel-industry.exe"))
    parser.add_argument("extra", nargs="*", help="further arguments passed to the game, e.g. --radius 512")
    args = parser.parse_args()

    folder = Path(tempfile.gettempdir()) / "voxel-industry" / "profiling" / f"{args.scenario}-{args.kind}"
    folder.mkdir(parents=True, exist_ok=True)
    records = {mode: [] for mode in MODES}
    for repeat in range(args.repeats):
        for mode in MODES:
            out = folder / f"{mode}-{repeat}.json"
            out.unlink(missing_ok=True)
            records[mode].append(run(args.exe, args.kind, args.scenario, mode, args.frames, args.size, args.extra, out))

    keys = (["fps", "frame_p50_ms", "frame_p99_ms", "cpu_render_encode_ms"] if args.kind == "render"
            else ["fps", "frame_p50_ms", "frame_p99_ms", "sim_ticks_per_s", "cpu_encode_and_gpu_wait_ms", "sim_tick_ms"])
    first = records["off"][0]
    print(f"scenario {args.scenario}: {first['width']}x{first['height']}, {first['render_mode']}, "
          f"{first['gpu']} ({first['gpu_backend']}), commit {first['commit']}, {args.kind}, {args.frames} frames x {args.repeats} runs")
    print(f"{'mode':<10}" + "".join(f"{key:>28}" for key in keys))
    for mode in MODES:
        row = [statistics.median(r[key] for r in records[mode] if r.get(key) is not None) for key in keys]
        print(f"{mode:<10}" + "".join(f"{value:>28.2f}" for value in row))
    print(f"records: {folder}")


if __name__ == "__main__":
    main()
