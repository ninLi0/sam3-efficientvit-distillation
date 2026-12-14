"""Run a fresh L0 training and evaluation study on one GPU after input setup."""
import argparse
import csv
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HARD = "human500+sam3"
MATCHED = "timing-human500+sam3"
STUDIES = ("main", "smoke", "controls", "losses", "replication", "draw-A", "draw-B", "pilot", "corners")


def plan(study, seeds, root, coco=True):
    """Return commands in dependency order. Each output belongs to just this study."""
    calls, scored = [], []
    draw = study[-1] if study.startswith("draw-") else "original"

    def call(script, *args):
        calls.append([sys.executable, "distill/" + script + ".py", *map(str, args)])

    def train(run, seed, *options, name=None):
        tag = f"{name or run}-s{seed}"
        call("train", "--run", run, "--seed", seed, "--draw", draw, "--out", root / tag, *options)
        return tag

    if study == "corners":
        call("train_corners", "--out", root / "pilot")
        return calls, []
    if study == "smoke":
        tag = train(HARD, 1, "--steps", 2, "--batch", 2, "--warmup", 1, "--no-eval")
        call("evaluate", "--set", "pilot", "--weights", root / tag / "model.pt",
             "--tag", tag, "--out", root / "eval", "--limit", 2, "--check-cpu", 0)
        return calls, []
    if study == "pilot":
        for rate in ("3e-6", "1e-5", "3e-5"):
            train("human500", 1, "--enc-lr", rate, name="human500-lr" + rate)
        for temp in (1, 2, 4):
            train("abl-soft", 1, "--tau", temp, name=f"soft-t{temp}")
        return calls, []

    if study == "main" or draw != "original":
        generator = train("human500", 100, "--no-eval")
        labels = root / "labels"
        call("train", "--make-self-labels", "--weights", root / generator / "model.pt",
             "--draw", draw, "--out", labels)
        if study == "main":
            scored.append("l0-original")
        for seed in seeds:
            if study == "main":
                scored.append(train("human500", seed, "--no-eval"))
            scored.append(train("human500+self", seed, "--self-labels", labels / "self.pt", "--no-eval"))
            scored.append(train(HARD, seed, "--no-eval"))
    elif study == "controls":
        scored.append(train(HARD, 1, "--no-eval", name=MATCHED))
        for run in ("abl-2pct", "sam3only", "humanall"):
            scored.append(train(run, 1, "--no-eval"))
    else:
        for seed in seeds:
            scored.append(train(HARD, seed, "--no-eval", name=MATCHED))
            if study == "losses":
                scored.append(train("abl-soft", seed, "--no-eval"))
                scored.append(train("pairs", seed, "--no-eval"))
            scored.append(train("mixed", seed, "--no-eval"))

    for tag in scored:
        for dataset in ("cod10k-test", "nc4k"):
            weights = [] if tag == "l0-original" else ["--weights", root / tag / "model.pt"]
            call("evaluate", "--set", dataset, "--tag", tag, "--out", root / "eval", *weights)
    for dataset in ("cod10k-test", "nc4k"):
        call("compare", "--set", dataset, "--results-dir", root)
    if coco:
        for tag in scored:
            weights = [] if tag == "l0-original" else ["--weights", root / tag / "state_dict.pt"]
            call("coco_eval", "--tag", coco_tag(tag), "--out", root / "coco", *weights)
    return calls, scored


def coco_tag(tag):
    return "l0-original-orcd" if tag == "l0-original" else tag


def summarize(root, tags, coco):
    rows = []
    for tag in tags:
        row = {"run": tag}
        for dataset, count in (("cod10k-test", 2026), ("nc4k", 4121)):
            result = json.loads((root / "eval" / f"{tag}-{dataset}.json").read_text())
            full = result["summary_full"]
            if (result["tag"], result["set"], full["n_images"]) != (tag, dataset, count) or result["limit"]:
                raise ValueError(f"Unexpected evaluation for {tag} on {dataset}")
            for key, column in (("iou", "top"), ("biou", "boundary"), ("single_iou", "single")):
                row[f"{dataset.split('-')[0]}_{column}_pct"] = 100 * full[key]["exact"]
        if coco:
            result = json.loads((root / "coco" / f"{coco_tag(tag)}.json").read_text())
            if result["tag"] != coco_tag(tag):
                raise ValueError(f"Unexpected COCO evaluation for {tag}")
            row["coco_box_pct"] = result["box"]["all"]
            row["coco_one_click_pct"] = result["point_1_click"]["all"]
        rows.append(row)
    with (root / "scores.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, default="main")
    parser.add_argument("--seeds", type=int, nargs="+", help="subset of seeds for this study")
    parser.add_argument("--skip-coco", action="store_true", help="score only COD10K and NC4K")
    parser.add_argument("--dry-run", action="store_true", help="print commands without writing files")
    args = parser.parse_args()
    allowed = {"main": [1, 2, 3], "losses": [1, 2, 3], "replication": [4, 5, 6]}.get(args.study, [1])
    seeds = args.seeds or allowed
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(allowed):
        parser.error(f"choose distinct seeds from {allowed}")
    if args.skip_coco and args.study == "corners":
        parser.error("the corner pilot requires COCO calibration")
    root = Path("runs") / "PREVIEW"
    if not args.dry_run:
        runs = ROOT / "runs"
        runs.mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix=f"{args.study}-", dir=runs)).relative_to(ROOT)
        print(f"Output directory: {ROOT / root}", flush=True)
    calls, tags = plan(args.study, seeds, root, not args.skip_coco)
    if not args.dry_run:
        (ROOT / root / "commands.json").write_text(json.dumps(calls, indent=2) + "\n")
    for cmd in calls:
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)
    if not args.dry_run:
        if tags:
            summarize(ROOT / root, tags, not args.skip_coco)
        print("Completed", ROOT / root)


if __name__ == "__main__":
    main()
