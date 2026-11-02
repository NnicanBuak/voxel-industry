"""Acceptance failures must fail closed, including missing images and invalid timings."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image
import optimization_suite as suite


class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="vi-optimization-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.before = self.root / "before"
        self.after = self.root / "after"
        for folder, fps in ((self.before, 50), (self.after, 55)):
            folder.mkdir()
            suite.write_json(folder / "manifest.json", {
                "complete": True, "radius_voxels": 512, "voxel_size_m": 0.1,
                "size": "1280x720", "render_mode": "standard", "backend": "vulkan",
                "runs": [{"name": "render-static-world-0", "exit_code": 0}],
            })
            suite.write_json(folder / "render-static-world-0.json", {
                "fps": fps, "frame_p50_ms": 1000 / fps, "frame_p99_ms": 25,
                "benchmark": "render", "scenario": "static-world", "machines": 2,
                "sim_ticks_per_s": 30, "sim_deferred_chunks": 0,
            })
            Image.new("RGBA", (4, 3), (10, 20, 30, 255)).save(folder / "render-static-world.png")
        self.args = SimpleNamespace(reference=self.before, candidate=self.after,
                                    out=self.root / "nested/result.json", regression=5,
                                    improvement=3, pixel_tolerance=0)

    def check(self):
        with contextlib.redirect_stdout(io.StringIO()):
            status = suite.compare(self.args)
        return status, json.loads(self.args.out.read_text(encoding="utf-8"))

    def change_record(self, **values):
        path = self.after / "render-static-world-0.json"
        item = json.loads(path.read_text(encoding="utf-8"))
        item.update(values)
        suite.write_json(path, item)

    def test_improvement_does_not_imply_full_acceptance(self):
        status, report = self.check()
        self.assertEqual(status, 0)
        self.assertTrue(report["performance_gate_passed"])
        self.assertFalse(report["full_acceptance"])

    def test_p99_and_tps_regressions_fail_despite_higher_fps(self):
        self.change_record(frame_p99_ms=40, sim_ticks_per_s=20)
        status, report = self.check()
        self.assertEqual(status, 1)
        self.assertTrue(any("frame_p99_ms" in e for e in report["errors"]))
        self.assertTrue(any("sim_ticks_per_s" in e for e in report["errors"]))

    def test_missing_reference_never_becomes_approved(self):
        (self.after / "render-static-world.png").unlink()
        self.assertEqual(self.check()[0], 1)

    def test_new_shadow_image_requires_review(self):
        Image.new("RGBA", (4, 3), (11, 20, 30, 255)).save(self.after / "render-static-world.png")
        status, report = self.check()
        self.assertEqual(status, 1)
        self.assertEqual(report["images"]["render-static-world.png"]["pixels_over_tolerance"], 12)

    def test_less_work_and_different_conditions_are_rejected(self):
        self.change_record(machines=1, sim_deferred_chunks=12)
        status, report = self.check()
        self.assertEqual(status, 1)
        self.assertTrue(any("machines" in e for e in report["errors"]))
        self.assertTrue(any("deferred" in e for e in report["errors"]))

    def test_incomplete_factory_is_rejected_even_when_timings_are_valid(self):
        self.change_record(workload_complete=False, factory_lines_built=34, factory_lines_skipped=14)
        self.assertEqual(self.check()[0], 1)

    def test_incomplete_and_invalid_runs_are_not_results(self):
        self.change_record(fps=0)
        with self.assertRaisesRegex(ValueError, "invalid timing"):
            suite.records(self.after)
        suite.write_json(self.after / "manifest.json", {"complete": False})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            suite.records(self.after)


if __name__ == "__main__":
    unittest.main()
