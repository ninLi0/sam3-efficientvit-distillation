# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24,<3"]
# ///
"""Recompute CPU latency and paired intervals from the two timing CSVs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

RECORDED = Path(__file__).resolve().parents[1] / "results/efficiency/cpu"
MODELS = ("released", "trained-s1")
METHODS = ("base", "layout", "fuse", "both")


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compare(before, after, indices):
    """Bootstrap paired images, keeping each image's prompts together."""
    if not all(np.all(np.isfinite(x) & (x > 0)) for x in (before, after)):
        raise ValueError("All latencies must be finite and positive")

    def medians(values):
        return np.median(values[indices].reshape(len(indices), -1), axis=1)

    ratio = np.median(before) / np.median(after)
    interval = np.percentile(medians(before) / medians(after), [2.5, 97.5])
    return dict(median_ratio=float(ratio), image_95=interval.tolist(),
                reduction_pct=float(100 * (1 - 1 / ratio)))


def analyze(folder, out=None):
    data = read_rows(folder / "prompt_cache.csv")
    single = read_rows(folder / "single_box.csv")
    if len(data) != 120 or len(single) != 240:
        raise ValueError("Expected two models and four encoder configurations on 60 images")
    ids = [(r["dataset"], r["id"]) for r in data if r["model"] == "released"]
    if len(set(ids)) != 60 or Counter(ds for ds, _ in ids) != {"cod10k-test": 30, "nc4k": 30}:
        raise ValueError("Expected 30 distinct images per dataset")
    indices = np.random.default_rng(65940).integers(0, len(ids), (10_000, len(ids)))
    results = {}

    def report(key, before, after):
        result = results[key] = compare(before, after, indices)
        lo, hi = result["image_95"]
        print(f"{key:20} {np.median(before):7.2f} -> {np.median(after):7.2f} ms   "
              f"{result['median_ratio']:.2f}x [{lo:.2f}, {hi:.2f}]   {result['reduction_pct']:+.2f}%")

    print("Median latency, speedup [95% image bootstrap interval], latency reduction")
    for model in MODELS:
        rows = [r for r in data if r["model"] == model]
        if ([(r["dataset"], r["id"]) for r in rows] != ids or
                any(int(r["identical"]) != 3 for r in rows) or
                Counter(r["reuse_first"] for r in rows) != {"True": 30, "False": 30}):
            raise ValueError(f"Mismatched images, masks or execution order for {model}")
        full, reuse = (np.array([[float(r[f"{mode}_{j}_ms"]) for j in range(3)] for r in rows])
                       for mode in ("full", "reuse"))
        report(model + "_repeat", full[:, 1:], reuse[:, 1:])
        report(model + "_3boxes", full.sum(axis=1), reuse.sum(axis=1))
        report(model + "_first", full[:, 0], reuse[:, 0])

    times = {}
    for method in METHODS:
        rows = [r for r in single if r["method"] == method]
        by_id = {(r["dataset"], r["image"]): float(r["time_ms"]) for r in rows}
        if set(by_id) != set(ids) or Counter(int(r["position"]) for r in rows) != {i: 15 for i in range(4)}:
            raise ValueError(f"Mismatched images or unbalanced execution order for {method}")
        times[method] = np.array([by_id[key] for key in ids])
        if method != "base":
            report("single_" + method, times["base"], times[method])
    changes = [int(r["changed_pixels"]) for r in single if r["method"] == "both"]
    print(f"Both optimizations: {changes.count(0)}/60 identical masks, at most {max(changes)} pixels changed")
    print("Reused features: all 360 masks identical")
    if out is not None:
        with out.open("x") as f:
            json.dump(results, f, indent=2, allow_nan=False)
            f.write("\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RECORDED, help="Folder containing both timing CSVs")
    parser.add_argument("--out", type=Path, help="Optional new JSON file")
    args = parser.parse_args()
    analyze(args.input, args.out)
