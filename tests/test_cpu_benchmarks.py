"""Check the recorded CPU results without loading a model."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "distill"))
from analyze_cpu import RECORDED, analyze, read_rows


class CpuBenchmarks(unittest.TestCase):
    def test_paired_intervals(self):
        expected = json.loads((RECORDED / "paired.json").read_text())
        with contextlib.redirect_stdout(io.StringIO()):
            actual = analyze(RECORDED)
        self.assertEqual(actual.keys(), expected.keys())
        for name, result in actual.items():
            for key, value in result.items():
                np.testing.assert_allclose(value, expected[name][key], rtol=1e-9)

    def test_single_box_summary(self):
        summary = json.loads((RECORDED / "single_box.json").read_text())
        rows = read_rows(RECORDED / "single_box.csv")
        for name, stats in summary["methods"].items():
            selected = [row for row in rows if row["method"] == name]
            ms = [float(row["time_ms"]) for row in selected]
            changes = [int(row["changed_pixels"]) for row in selected]
            self.assertEqual(len(ms), 60)
            self.assertEqual(changes.count(0), stats["identical"])
            self.assertEqual(max(changes), stats["max_changed_pixels"])
            np.testing.assert_allclose(np.percentile(ms, [50, 95]), stats["median_p95_ms"], atol=.00051)
            self.assertAlmostEqual(np.mean([float(r["iou"]) for r in selected]), stats["mean_iou"])
            self.assertAlmostEqual(min(float(r["agreement"]) for r in selected), stats["min_agreement"])

    def test_prompt_cache_summary(self):
        summary = json.loads((RECORDED / "prompt_cache.json").read_text())
        rows = read_rows(RECORDED / "prompt_cache.csv")
        for name, stats in summary["models"].items():
            selected = [row for row in rows if row["model"] == name]
            self.assertEqual(len(selected), stats["images"])
            self.assertEqual(sum(int(r["identical"]) for r in selected), stats["identical_masks"])
            for mode in ("full", "reuse"):
                ms = np.array([[float(r[f"{mode}_{i}_ms"]) for i in range(3)] for r in selected])
                for key, times in [("first", ms[:, 0]), ("later", ms[:, 1:]), ("total", ms.sum(axis=1))]:
                    np.testing.assert_allclose(np.percentile(times, [50, 95]),
                                               stats[f"{mode}_{key}_ms"], atol=.00051)
