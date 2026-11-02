#!/usr/bin/env python3
"""Sequential, reproducible render/frame runs and strict visual/performance comparison.

Outputs belong outside the checkout. Pillow is needed only for PNG comparisons.
An executable's SHA-256 identifies the actual build even when the checkout is dirty.
The performance gate is not a substitute for cargo tests or shadow correctness tests.
"""
import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("static-world", "many-models", "voxel-flow", "smoke", "factory", "full-simulation")
CONDITIONS = ("benchmark", "scenario", "scale", "gpu", "gpu_backend", "gpu_driver", "width", "height",
              "render_scale", "render_mode", "gi", "shadows", "raster_near_voxels", "dust",
              "fog_density", "object_draw_radius_m", "profiling", "frames", "warmup_frames", "sim_unlimited", "machines")


def peak_memory(process):
    """Windows peak resident bytes, including startup/warmup; never claim this is VRAM."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize",
            "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
            "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]

    query = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    query.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if query(int(process._handle), ctypes.byref(counters), counters.cb):
        return counters.PeakWorkingSetSize
    return None


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def output_dir(value):
    path = Path(value).resolve()
    if path == ROOT or ROOT in path.parents:
        raise argparse.ArgumentTypeError("outputs must be outside the repository")
    return path


def run(args):
    variants = [("reference", args.exe, args.project_root)]
    if args.candidate_exe:
        variants.append(("candidate", args.candidate_exe, args.candidate_project_root or args.project_root))
    targets = []
    for label, executable, project in variants:
        exe = executable.resolve(strict=True)
        project = project.resolve(strict=True)
        out = args.out / label if args.candidate_exe else args.out
        out.mkdir(parents=True, exist_ok=True)
        if (out / "manifest.json").exists():
            raise ValueError("output already contains a manifest; use a fresh directory")
        manifest = {"exe": str(exe), "exe_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
                    "project_root": str(project), "radius_voxels": args.radius,
                    "voxel_size_m": 0.1, "size": args.size, "render_mode": args.render_mode,
                    "backend": args.backend, "runs": [], "complete": False}
        write_json(out / "manifest.json", manifest)
        targets.append((label, exe, project, out, manifest))
    for repeat in range(args.repeats):
        for kind in args.kinds:
            for scenario in args.scenarios:
                # Interleave identical cases and reverse the order on every repeat.
                for label, exe, project, out, manifest in (targets if repeat % 2 == 0 else targets[::-1]):
                    run_case(args, repeat, kind, scenario, label, exe, project, out, manifest)
    for _, _, _, out, manifest in targets:
        manifest["complete"] = True
        write_json(out / "manifest.json", manifest)


def run_case(args, repeat, kind, scenario, label, exe, project, out, manifest):
    env = dict(os.environ, RUST_LOG="info,wgpu_core=warn,wgpu_hal=warn,naga=warn",
               VI_LOG_DIR=str(out / "logs"), VI_ASSETS=str(project / "assets"))
    name = f"{kind}-{scenario}-{repeat}"
    report = out / f"{name}.json"
    command = [str(exe), f"--bench-{kind}", str(args.frames), "--bench-scenario", scenario,
               "--radius", str(args.radius), "--size", args.size, "--scale", str(args.scale),
               "--backend", args.backend, "--render-mode", args.render_mode,
               "--profiling", args.profiling, "--bench-out", str(report)]
    if kind == "render" and repeat == 0:
        command += ["--screenshot", str(out / f"{kind}-{scenario}.png")]
    entry = {"name": name, "command": command, "exit_code": None}
    manifest["runs"].append(entry)
    write_json(out / "manifest.json", manifest)
    started = time.monotonic()
    with (out / f"{name}.log").open("w", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(command, cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT)
            peak_bytes = None
            while process.poll() is None:
                sample = peak_memory(process)
                if sample is not None:
                    peak_bytes = max(peak_bytes or 0, sample)
                if time.monotonic() - started > args.timeout:
                    process.kill()
                    process.wait()
                    raise subprocess.TimeoutExpired(command, args.timeout)
                time.sleep(0.05)
        except subprocess.TimeoutExpired:
            entry.update(error="timeout", elapsed_s=time.monotonic() - started)
            write_json(out / "manifest.json", manifest)
            raise RuntimeError(f"{name}: timed out (not a successful run)") from None
    entry.update(exit_code=process.returncode, elapsed_s=time.monotonic() - started)
    write_json(out / "manifest.json", manifest)
    if process.returncode or not report.exists():
        raise RuntimeError(f"{name}: failed; see {out / (name + '.log')}")
    record = json.loads(report.read_text(encoding="utf-8"))
    record["process_peak_resident_bytes"] = peak_bytes
    record["process_memory_scope"] = "whole process including setup/warmup; not GPU memory"
    layout = re.search(r"factory x\d+: (\d+) lines .*?, (\d+) skipped, (\d+) machines",
                       (out / f"{name}.log").read_text(encoding="utf-8", errors="replace"))
    if scenario in ("factory", "full-simulation"):
        record["workload_complete"] = bool(layout and int(layout[1]) == 48 * args.scale and int(layout[2]) == 0)
        record["factory_lines_built"] = int(layout[1]) if layout else None
        record["factory_lines_skipped"] = int(layout[2]) if layout else None
    else:
        record["workload_complete"] = True
    write_json(report, record)
    if not math.isfinite(record.get("fps", 0)) or record.get("fps", 0) <= 0:
        raise RuntimeError(f"{name}: invalid FPS")
    print(f"{label} {name}: {record['fps']:.2f} FPS, p99 {record['frame_p99_ms']:.2f} ms, complete={record['workload_complete']}", flush=True)


def compare_image(reference, candidate, tolerance):
    from PIL import Image, ImageChops
    with Image.open(reference) as a, Image.open(candidate) as b:
        if a.size != b.size:
            return {"passed": False, "error": "image dimensions differ"}
        diff = ImageChops.difference(a.convert("RGBA"), b.convert("RGBA"))
        histogram = diff.histogram()
        maximum = max(i % 256 for i, count in enumerate(histogram) if count)
        total = sum((i % 256) * count for i, count in enumerate(histogram))
        pixels = diff.tobytes()
        changed = sum(max(pixels[i:i + 4]) > tolerance for i in range(0, len(pixels), 4))
        return {"passed": maximum <= tolerance, "max_channel_difference": maximum,
                "mean_channel_difference": total / (a.width * a.height * 4),
                "pixels_over_tolerance": changed}


def records(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise ValueError(f"incomplete suite: {folder}")
    grouped = {}
    names = set()
    for run in manifest["runs"]:
        name = run["name"]
        if name in names or run.get("exit_code") != 0:
            raise ValueError(f"duplicate or failed run: {name}")
        names.add(name)
        item = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        if any(not isinstance(item.get(key), (float, int)) or not math.isfinite(item[key]) or item[key] <= 0
               for key in ("fps", "frame_p50_ms", "frame_p99_ms")):
            raise ValueError(f"invalid timing record: {name}")
        grouped.setdefault(name.rsplit("-", 1)[0], []).append(item)
    if not grouped:
        raise ValueError("empty suite")
    return manifest, grouped


def compare(args):
    before_manifest, before = records(args.reference)
    after_manifest, after = records(args.candidate)
    result = {"performance_gate_passed": False, "full_acceptance": False,
              "full_acceptance_requires": "green cargo tests, shadow correctness, and review of new shadow references",
              "errors": [], "metrics": {}, "images": {}}
    for key in ("radius_voxels", "voxel_size_m", "size", "render_mode", "backend"):
        if before_manifest[key] != after_manifest[key]:
            result["errors"].append(f"different condition: {key}")
    if before.keys() != after.keys():
        result["errors"].append("different scenario sets")
    for case in sorted(before.keys() & after.keys()):
        old, new = before[case], after[case]
        if len(old) != len(new):
            result["errors"].append(f"{case}: different repeat counts")
        for field in CONDITIONS:
            if any(r.get(field) != old[0].get(field) for r in old + new):
                result["errors"].append(f"{case}: different {field}")
        if any(r.get("workload_complete") is False for r in old + new):
            result["errors"].append(f"{case}: factory scenario was not fully constructed")
        metrics = {}
        for field in ("fps", "frame_p50_ms", "frame_p99_ms", "sim_ticks_per_s", "sim_tick_ms",
                      "cpu_physics_ms", "cpu_gpu_upload_prep_ms", "gpu_upload_bytes_per_frame",
                      "draw_calls", "process_peak_resident_bytes", "sim_deferred_chunks", "sim_deferred_machines"):
            if all(isinstance(r.get(field), (float, int)) and math.isfinite(r[field]) for r in old + new):
                a, b = (statistics.median(r[field] for r in group) for group in (old, new))
                change = (b / a - 1) * 100 if a else None
                metrics[field] = {"before": a, "after": b, "change_percent": change}
                if change is not None and ((field in ("fps", "sim_ticks_per_s") and change < -args.regression)
                                          or (field == "frame_p99_ms" and change > args.regression)):
                    result["errors"].append(f"{case}: regression in {field} ({change:+.1f}%)")
                if field in ("sim_deferred_chunks", "sim_deferred_machines") and b > a:
                    result["errors"].append(f"{case}: deferred work increased ({field})")
        result["metrics"][case] = metrics
    old_images = {p.name for p in args.reference.glob("*.png")}
    new_images = {p.name for p in args.candidate.glob("*.png")}
    if not old_images or old_images != new_images:
        result["errors"].append("missing or different visual reference sets")
    for name in sorted(old_images & new_images):
        check = compare_image(args.reference / name, args.candidate / name, args.pixel_tolerance)
        result["images"][name] = check
        if not check["passed"]:
            result["errors"].append(f"{name}: visual mismatch (requires review, never auto-approved)")
    # Use the geometric mean across the entire suite, not a sum of local speedups.
    ratios = [v["fps"]["after"] / v["fps"]["before"] for v in result["metrics"].values() if "fps" in v]
    gain = (math.exp(statistics.mean(math.log(r) for r in ratios)) - 1) * 100 if ratios else 0
    result["fps_geomean_gain_percent"] = gain
    if gain < args.improvement:
        result["errors"].append(f"suite gain {gain:.2f}% below required {args.improvement:.2f}%")
    result["performance_gate_passed"] = not result["errors"]
    write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["performance_gate_passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("run")
    bench.add_argument("--exe", type=Path, required=True)
    bench.add_argument("--project-root", type=Path, default=ROOT)
    bench.add_argument("--candidate-exe", type=Path, help="alternate baseline/candidate runs on one GPU")
    bench.add_argument("--candidate-project-root", type=Path)
    bench.add_argument("--out", type=output_dir, required=True)
    bench.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    bench.add_argument("--kinds", nargs="+", choices=("render", "frames"), default=["render", "frames"])
    bench.add_argument("--frames", type=int, default=180)
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--radius", type=int, default=1024)
    bench.add_argument("--scale", type=int, default=1)
    bench.add_argument("--size", default="1280x720")
    bench.add_argument("--backend", choices=("vulkan", "dx12"), default="vulkan")
    bench.add_argument("--render-mode", choices=("standard", "cached"), default="standard")
    bench.add_argument("--profiling", choices=("off", "benchmark"), default="benchmark")
    bench.add_argument("--timeout", type=int, default=300)
    check = commands.add_parser("compare")
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--candidate", type=Path, required=True)
    check.add_argument("--out", type=output_dir, required=True)
    check.add_argument("--regression", type=float, default=5.0)
    check.add_argument("--improvement", type=float, default=3.0)
    check.add_argument("--pixel-tolerance", type=int, default=0)
    args = parser.parse_args()
    if args.command == "run":
        if min(args.frames, args.repeats, args.radius, args.scale, args.timeout) <= 0:
            parser.error("counts and timeout must be positive")
        run(args)
        return 0
    if not 0 <= args.pixel_tolerance <= 255 or min(args.regression, args.improvement) < 0:
        parser.error("invalid comparison thresholds")
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
