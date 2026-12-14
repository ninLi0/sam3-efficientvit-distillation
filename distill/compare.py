"""Compare models on a test set (see distill/README.md).

Reads <results-dir>/eval/<tag>-<set>.json (distill/evaluate.py). Tags ending in -s<seed> are seeds of one run: their
per-image numbers are averaged over seeds before comparing, and the spread of the seed means is reported separately.
For each metric: the mean per model, and for the planned comparisons a paired 95% bootstrap interval over test images
(10,000 resamples, the same resamples for every comparison), on the full test set and on the deduplicated set
(analysis/test-overlap/). Primary metric: exact box, top-ranked of 3 by the IoU head ("top_exact").

Usage: .venv/bin/python distill/compare.py --set cod10k-test
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

DEFAULT_RESULTS_DIR = C.ROOT / "runs/evaluation"
N_BOOT, BOOT_SEED = 10000, 20261128
ORDER = ["l0-original", "human500", "human500+self", "human500+sam3", "sam3only", "humanall", "abl-2pct", "abl-soft", "pairs", "mixed",
         "timing-human500+sam3", "l1-original", "l2-original", "sam3-original"]
COMPARISONS = [("human500+sam3", "human500"), ("human500+sam3", "human500+self"),  # the hypothesis
               ("human500+self", "human500"), ("human500+sam3", "l0-original"), ("human500", "l0-original"),
               ("sam3only", "human500+sam3"), ("humanall", "human500+sam3"),
               ("abl-2pct", "timing-human500+sam3"), ("abl-soft", "timing-human500+sam3"),
               ("mixed", "timing-human500+sam3"), ("pairs", "timing-human500+sam3"),
               ("pairs", "abl-soft"),
               ("human500+sam3", "l1-original"), ("human500+sam3", "l2-original"),
               ("human500+sam3", "sam3-original"), ("sam3-original", "l0-original")]
METRICS = {
    "top_exact": lambda r: r["iou"][0], "single_exact": lambda r: r["single_iou"][0],
    "top_biou_exact": lambda r: r["biou"][0], "single_biou_exact": lambda r: r["single_biou"][0],
    **{f"{name}_jitter_{s}": (lambda r, key=key, j=j: float(np.mean(r[key][1 + 5 * j: 6 + 5 * j])))
       for name, key in (("top", "iou"), ("single", "single_iou"),
                         ("top_biou", "biou"), ("single_biou", "single_biou"))
       for j, s in enumerate(C.LEVELS[1:])},
}


def load(name, eval_dir):
    runs = defaultdict(dict)  # run -> seed tag -> {id: record}
    for p in sorted(eval_dir.glob(f"*-{name}.json")):
        d = json.loads(p.read_text())
        if d.get("limit"):
            continue
        m = re.match(r"(.+)-s(\d+)$", d["tag"])
        run, seed = (m[1], int(m[2])) if m else (d["tag"], None)
        runs[run][seed] = {r["id"]: r for r in d["records"]}
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["cod10k-test", "nc4k", "pilot"])
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                    help="directory containing eval/ for this comparison")
    args = ap.parse_args()
    eval_dir = args.results_dir / "eval"
    runs = load(args.set, eval_dir)
    if not runs:
        ap.error(f"no complete {args.set} evaluations found in {eval_dir}")
    for ablation, control in COMPARISONS:
        if ablation.startswith("abl-") and ablation in runs and control not in runs:
            print(f"Skipping {ablation} comparison: missing matched full-tuning control {control} "
                  f"for {args.set} in {eval_dir}.", file=sys.stderr)
    ids = sorted(next(iter(next(iter(runs.values())).values())))
    for run, seeds in runs.items():
        for s, recs in seeds.items():
            assert sorted(recs) == ids, f"{run} seed {s}: different images"
    excluded = C.dedup_ids(args.set) or set()
    subsets = {"full": np.ones(len(ids), bool)}
    if excluded:
        subsets["dedup"] = np.array([i not in excluded for i in ids])
    names = [r for r in ORDER if r in runs] + sorted(r for r in runs if r not in ORDER)
    out = {"set": args.set, "n_images": len(ids), "bootstrap": f"{N_BOOT} paired resamples of images, seed {BOOT_SEED}",
           "seeds": {r: sorted(s for s in runs[r] if s is not None) for r in names}, "subsets": {}}
    for sub, keep in subsets.items():
        n = int(keep.sum())
        ix = np.random.default_rng(BOOT_SEED).integers(0, n, (N_BOOT, n), dtype=np.int32)
        res = {"n_images": n, "means": {}, "seed_spread": {}, "comparisons": {}}
        seed_means = {}
        for metric, fn in METRICS.items():
            per = {}  # run -> per-image value averaged over seeds
            for r in names:
                vals = np.array([[fn(runs[r][s][i]) for i in ids] for s in runs[r]])[:, keep]
                per[r] = vals.mean(0)
                res["means"].setdefault(r, {})[metric] = float(per[r].mean())
                if metric == "top_exact":
                    seed_means[r] = dict(zip(runs[r], vals.mean(1)))
                if len(runs[r]) > 1:
                    sm = vals.mean(1)
                    res["seed_spread"].setdefault(r, {})[metric] = {"seed_means": sm.tolist(), "std": float(sm.std(ddof=1))}
            for a, b in COMPARISONS:
                if a in per and b in per:
                    d = per[a] - per[b]
                    lo, hi = np.quantile(d[ix].mean(1), [0.025, 0.975])
                    comparison = {"diff": float(d.mean()), "ci95": [float(lo), float(hi)],
                                  "share_a_better": float((d > 0).mean())}
                    if metric == "top_exact":
                        seeds = sorted((seed_means[a].keys() & seed_means[b].keys()) - {None})
                        if seeds:
                            comparison["paired_seed_diffs"] = {
                                s: float(seed_means[a][s] - seed_means[b][s]) for s in seeds}
                    res["comparisons"].setdefault(f"{a} - {b}", {})[metric] = comparison
        out["subsets"][sub] = res
    path = args.results_dir / f"compare-{args.set}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    for sub, res in out["subsets"].items():
        print(f"\n## {args.set}, {sub} ({res['n_images']} images); mean IoU x100")
        print("| model | seeds | top exact | single exact | top ±10% | top bIoU exact |")
        print("|---|---|---|---|---|---|")
        for r in names:
            m = res["means"][r]
            sd = res["seed_spread"].get(r, {}).get("top_exact", {}).get("std")
            print(f"| {r} | {len(runs[r])} | {100 * m['top_exact']:.2f}{f' (sd {100 * sd:.2f})' if sd else ''} | "
                  f"{100 * m['single_exact']:.2f} | {100 * m['top_jitter_0.1']:.2f} | {100 * m['top_biou_exact']:.2f} |")
        print("\n| comparison (top exact) | diff | 95% CI |")
        print("|---|---|---|")
        for k, v in res["comparisons"].items():
            c = v["top_exact"]
            print(f"| {k} | {100 * c['diff']:+.2f} | [{100 * c['ci95'][0]:+.2f}, {100 * c['ci95'][1]:+.2f}] |")
    print("\nwrote", path)


if __name__ == "__main__":
    main()
