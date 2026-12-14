# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24,<3", "onnxruntime>=1.18,<2", "pillow>=10,<14"]
# ///
"""Run a small CPU experiment with three L0 models. Use --recorded for saved scores."""

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from distill.cpu_inputs import fingerprint

ROOT = Path(__file__).resolve().parent
SCORES = ROOT / "results/main/box-iou.csv"
EXPECTED = {"cod10k-test": 2026, "nc4k": 4121}
ARMS = {"human": "human500", "self": "human500+self", "sam3": "human500+sam3"}
BOOTSTRAPS, SEED = 10_000, 20261128


def test_ids(name):
    path = ROOT / f"distill/boxes/boxes-{name}.json"
    ids = sorted(row["id"] for row in json.loads(path.read_text())["images"])
    if len(ids) != EXPECTED[name] or len(set(ids)) != len(ids):
        raise ValueError(f"Unexpected or duplicate IDs in {path}")
    return ids


def read_scores():
    """One row per test image with the same image order across models and seeds."""
    columns = ["released"] + [f"{a}_{s}" for a in ARMS for s in (1, 2, 3)]
    grouped = {name: {} for name in EXPECTED}
    with SCORES.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        if next(reader) != ["dataset", "image_id", *columns]:
            raise ValueError("Unexpected score columns")
        for name, key, *scores in reader:
            if name not in grouped or key in grouped[name] or len(scores) != len(columns):
                raise ValueError(f"Invalid or duplicate row for {name}/{key}")
            grouped[name][key] = [float(v) for v in scores]

    for name, rows in grouped.items():
        ids = test_ids(name)
        if sorted(rows) != ids:
            raise ValueError(f"Image IDs do not match the frozen {name} boxes")
        values = np.array([rows[i] for i in ids])
        if not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f"Invalid IoU in {name}")
        arms = {"released": values[:, :1]}
        for j, arm in enumerate(ARMS):
            start = 1 + 3 * j
            arms[arm] = values[:, start:start + 3]
        yield name, ids, arms


def cpu_scores(args, metadata):
    """Use the demo predictor on original test images, with no cached predictions."""
    import torch

    sys.path.insert(0, str(ROOT / "distill"))
    import common as C
    from box_inference import BoxModel

    torch.set_num_threads(4)
    weights = {"released": C.L0_CKPT}
    for arm, tag in ARMS.items():
        if args.controls or (not args.released_only and arm == "sam3"):
            weights[arm] = args.runs / f"{tag}-s1" / "model.pt"
    for path in weights.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint {path}. See distill/experiment.md.")
    metadata["checkpoint_sha256"] = {k: fingerprint(p) for k, p in weights.items()}
    if len(set(metadata["checkpoint_sha256"].values())) != len(weights):
        raise ValueError("Two model roles use the same checkpoint")
    metadata["torch"] = str(torch.__version__)
    models = {k: BoxModel(weights=None if k == "released" else p, device="cpu")
              for k, p in weights.items()}

    for name in EXPECTED:
        ids = test_ids(name)
        if not args.full:
            ids = sorted(np.random.default_rng(SEED).choice(ids, args.limit, replace=False).tolist())
        boxes = C.load_boxes(name)
        photos, masks = [args.data / Path(p).relative_to("data") for p in C.SETS[name][:2]]
        scores = {k: np.empty((len(ids), 1)) for k in models}
        for j, image_id in enumerate(ids):
            rgb, gt, _, ref = C.L0H.load("cod10k", photos / f"{image_id}.jpg", masks / f"{image_id}.png")
            box = boxes[image_id]["0.0"][0]
            if ref is None or not np.array_equal(ref, box) or gt.shape != rgb.shape[:2]:
                raise ValueError(f"Image, mask or prompt mismatch for {name}/{image_id}")
            for k, model in models.items():
                model.set_image(rgb)
                pred = model.predict(box)
                if pred.shape != gt.shape:
                    raise ValueError(f"Wrong mask size for {name}/{image_id}")
                scores[k][j, 0] = (pred & gt).sum() / (pred | gt).sum()
            if j == 0 or (j + 1) % 100 == 0:
                print(f"{name}: {j + 1}/{len(ids)}", flush=True)
        yield name, ids, scores


def portable_scores(folder, metadata):
    """Run three exported L0 models on identical, preprocessed test inputs."""
    import onnxruntime as ort

    automatic = folder is None
    if automatic:
        from distill import cpu_inputs
        folder = ROOT / "data/cpu-v1"
        manifest_path = ROOT / "distill/cpu-inputs.json"
    else:
        manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["version"], manifest["sample_seed"], manifest["training_seed"]) != (1, SEED, 1):
        raise ValueError("Unexpected CPU package version or seed")

    def checked(record, expected):
        path = folder / expected
        if record["file"] != expected or fingerprint(path) != record["sha256"]:
            raise ValueError(f"Wrong or damaged CPU input: {expected}")
        return path

    models = manifest["models"]
    roles = ("released", "self", "sam3")
    if set(models) != set(roles) or len({m["sha256"] for m in models.values()}) != len(roles):
        raise ValueError("Expected three distinct L0 models")
    samples = manifest["images"]
    expected = [(name, key) for name in EXPECTED
                for key in sorted(np.random.default_rng(SEED).choice(test_ids(name), 8, replace=False).tolist())]
    if [(s["dataset"], s["image_id"]) for s in samples] != expected:
        raise ValueError("CPU sample does not match the fixed test IDs")
    if automatic:
        print("Checking 16 test photos and masks from Hugging Face. Missing files will download.", flush=True)
        files = cpu_inputs.sample_files(folder, samples)
        boxes = {}
        for name in EXPECTED:
            source = ROOT / f"distill/boxes/boxes-{name}.json"
            for row in json.loads(source.read_text())["images"]:
                boxes[name, row["id"]] = row["boxes"]["0.0"][0]

    inputs = []
    for i, sample in enumerate(samples):
        if automatic:
            inputs.append(cpu_inputs.preprocess(*files[i], boxes[expected[i]]))
            continue
        path = checked(sample, f"{sample['dataset']}-{i:02d}.npz")
        with np.load(path, allow_pickle=False) as data:
            feed = {key: data[key] for key in ("image", "box", "size")}
            target = data["target"]
        if (target.dtype != np.bool_ or target.shape != tuple(feed["size"][2:])
                or not target.any() or not np.isfinite(feed["image"]).all()):
            raise ValueError(f"Invalid input or mask in {path.name}")
        inputs.append((feed, target))

    metadata.update(onnxruntime=ort.__version__, training_seed=1,
                    package_sha256=fingerprint(manifest_path),
                    checkpoint_sha256={k: models[k]["checkpoint_sha256"] for k in roles})
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    scores = {name: {role: [] for role in roles} for name in EXPECTED}
    for role in roles:
        if automatic:
            print(f"Checking {role}.onnx (download from GitHub if needed, 133 MiB)...", flush=True)
            path = cpu_inputs.fetch(f"{cpu_inputs.MODELS}/{role}.onnx", folder / f"{role}.onnx",
                                    models[role]["sha256"])
        else:
            path = checked(models[role], role + ".onnx")
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        label = {"released": "pretrained L0", "self": "L0 with self-labels", "sam3": "L0 with SAM 3 labels"}[role]
        print(f"Running {label} on {len(inputs)} images...", flush=True)
        for (name, key), (feed, target) in zip(expected, inputs):
            pred = session.run(["mask"], feed)[0]
            if pred.dtype != np.bool_ or pred.shape != target.shape:
                raise ValueError(f"Invalid mask for {role} on {key}")
            scores[name][role].append((pred & target).sum() / (pred | target).sum())
        del session
    for name in EXPECTED:
        ids = [key for dataset, key in expected if dataset == name]
        yield name, ids, {k: np.array(v)[:, None] for k, v in scores[name].items()}


def summarize(arms, resample=True):
    """Average over seeds first. Resample matched images in small batches."""
    means = {k: a.mean(axis=1) * 100 for k, a in arms.items()}
    n = len(means["released"])
    out = {"images": n, "mean_iou_pct": {k: float(v.mean()) for k, v in means.items()},
           "per_seed_iou_pct": {k: (v.mean(axis=0) * 100).tolist() for k, v in arms.items()
                                if k != "released"}, "sam3_minus_control": {}}
    if "sam3" not in means:
        return out
    diffs = {k: means["sam3"] - v for k, v in means.items() if k != "sam3"}
    if not resample:
        out["sam3_minus_control"] = {k: {"points": float(v.mean())} for k, v in diffs.items()}
        return out
    rng = np.random.default_rng(SEED)
    draws = {k: np.empty(BOOTSTRAPS) for k in diffs}
    for start in range(0, BOOTSTRAPS, 100):
        ix = rng.integers(0, n, (100, n), dtype=np.int32)
        for k, delta in diffs.items():
            draws[k][start:start + 100] = delta[ix].mean(axis=1)
    for k, delta in diffs.items():
        out["sam3_minus_control"][k] = {
            "points": float(delta.mean()), "ci95": np.quantile(draws[k], [.025, .975]).tolist()}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Use PyTorch with original test images and weights")
    mode_group.add_argument("--recorded", action="store_true", help="Recompute statistics from saved per-image scores")
    mode_group.add_argument("--bundle", type=Path, help="Use locally exported models and test inputs instead of downloading")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--controls", action="store_true", help="Also load Human-500 and self-trained L0")
    models.add_argument("--released-only", action="store_true", help="Only run the public L0 checkpoint")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--limit", type=int, help="Images per dataset in live mode (default 8)")
    group.add_argument("--full", action="store_true", help="All images in live mode")
    parser.add_argument("--runs", type=Path, help="Parent of the seed-1 checkpoint folders")
    parser.add_argument("--data", type=Path, help="Parent of cod10k/ and nc4k/")
    parser.add_argument("--out", type=Path, help="New output directory (default unique folder in runs/)")
    args = parser.parse_args()
    if not args.live and any([args.controls, args.released_only, args.limit is not None,
                              args.full, args.runs, args.data]):
        parser.error("Model and dataset options require --live")
    if args.released_only and args.runs:
        parser.error("--released-only does not use --runs")
    if args.limit is not None and not 2 <= args.limit <= min(EXPECTED.values()):
        parser.error("--limit must be between 2 and 2026")
    portable = not (args.recorded or args.live)
    if args.recorded and not SCORES.is_file():
        parser.error("Saved scores are only in the source repository. Run --recorded from that checkout.")
    if args.live and not (ROOT / "distill/box_inference.py").is_file():
        parser.error("The PyTorch pipeline requires the full source repository. See the CPU guide.")
    if portable:
        manifest = args.bundle / "manifest.json" if args.bundle else ROOT / "distill/cpu-inputs.json"
        if not manifest.is_file():
            parser.error(f"CPU inputs are missing. Expected {manifest}. See the CPU guide in README.md.")
    args.limit = args.limit or 8
    args.runs = args.runs or ROOT / "runs"
    args.data = args.data or ROOT / "data"
    if args.out:
        if args.out.exists():
            parser.error(f"{args.out} already exists. Choose a new directory or omit --out.")
        args.out.mkdir(parents=True)
    else:
        (ROOT / "runs").mkdir(exist_ok=True)
        args.out = Path(tempfile.mkdtemp(prefix="experiment-", dir=ROOT / "runs"))

    if portable:
        mode = "Fresh CPU inference on 8 images per dataset, seed 1. This small sample differs from the full study."
    elif args.recorded:
        mode = "Saved exact-box scores, seeds 1-3. No models are run."
    else:
        mode = "PyTorch CPU inference, released L0 only" if args.released_only else "PyTorch CPU inference, seed 1"
    print(mode, flush=True)
    resample = not (portable or args.released_only)
    results = {"mode": mode, "resamples": BOOTSTRAPS if resample else 0, "random_seed": SEED, "datasets": {}}
    if args.recorded:
        results["scores_sha256"] = fingerprint(SCORES)
        source = read_scores()
    elif args.live:
        results["scope"] = "full" if args.full else "sample"
        source = cpu_scores(args, results)
    else:
        results["scope"] = "sample"
        source = portable_scores(args.bundle, results)
    for name, ids, arms in source:
        record = summarize(arms, resample=resample)
        results["datasets"][name] = record
        if not args.recorded:
            with (args.out / f"{name}.csv").open("x", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["image_id", *arms])
                writer.writerows(zip(ids, *(a[:, 0] for a in arms.values())))
        print(f"\n{name} ({len(ids)} images)  mean IoU (%)")
        labels = {"released": "Pretrained L0", "self": "L0 + self-labels", "sam3": "L0 + SAM 3 labels",
                  "human": "Human-500"}
        print("  ".join(f"{labels[k]} {value:.2f}" for k, value in record["mean_iou_pct"].items()))
        for k, change in record["sam3_minus_control"].items():
            line = f"  L0 + SAM 3 labels vs {labels[k]}: {change['points']:+.2f} pts"
            if "ci95" in change:
                lo, hi = change["ci95"]
                line += f"  (95% CI {lo:.2f}, {hi:.2f})"
            print(line)
    dest = args.out / "summary.json"
    dest.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(f"\nSaved {dest}")


if __name__ == "__main__":
    main()
