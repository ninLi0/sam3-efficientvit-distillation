"""Create or verify the fixed training splits.

Sort candidate filenames and shuffle with the configured dataset seed.
Assign the first 300 images to the pilot and the next 500 to human-mask
training. The remaining images supply box prompts. Exclude empty masks,
size mismatches, and two COD10K train/test duplicates documented by SINet-V2
(https://github.com/GewelsJI/SINet-V2). The frozen split files record the IDs.

Usage: .venv/bin/python analysis/pilot/make_split.py --check
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "splits"
SPLIT_SEED = 20261120
SIZES = {"pilot": 300, "human": 500}
COD10K_TEST_DUPLICATES = ["COD10K-CAM-1-Aquatic-3-Crab-32", "COD10K-CAM-2-Terrestrial-23-Cat-1506"]
SETS = {
    "cod10k": {"k": 0, "image_dir": "data/cod10k/TrainDataset/Imgs", "gt_dir": "data/cod10k/TrainDataset/GT",
               "prefix": "COD10K-CAM-", "expected": 3040},
    "dis5k": {"k": 1, "image_dir": "data/hqseg/DIS5K/DIS-TR/im", "gt_dir": "data/hqseg/DIS5K/DIS-TR/gt",
              "prefix": "", "expected": 3000},
}
Image.MAX_IMAGE_PIXELS = None  # DIS5K holds very large, trusted-format JPEGs


def make(name):
    cfg = SETS[name]
    im_dir, gt_dir = ROOT / cfg["image_dir"], ROOT / cfg["gt_dir"]
    names = sorted(p.stem for p in im_dir.glob("*.jpg") if p.stem.startswith(cfg["prefix"]))
    if len(names) != cfg["expected"]:
        raise SystemExit(f"{name}: {len(names)} images in {im_dir}, expected {cfg['expected']}")
    excluded = []
    if name == "cod10k":
        for d in COD10K_TEST_DUPLICATES:
            if d not in names:
                raise SystemExit(f"{d} not found in {im_dir}")
            excluded.append({"id": d, "reason": "also in the COD10K test set (SINet-V2 README notice, 2021/10/09)"})
    keep = []
    for n in names:
        if any(e["id"] == n for e in excluded):
            continue
        gt_path = gt_dir / f"{n}.png"
        if not gt_path.exists():
            raise SystemExit(f"{name}: no mask for {n}")
        gt = Image.open(gt_path)
        if gt.size != Image.open(im_dir / f"{n}.jpg").size:
            excluded.append({"id": n, "reason": f"image size differs from mask size {gt.size}"})
            continue
        if not (np.asarray(gt.convert("L")) > 127).any():
            excluded.append({"id": n, "reason": "empty ground-truth mask"})
            continue
        keep.append(n)
    order = np.random.default_rng(SPLIT_SEED + cfg["k"]).permutation(len(keep))
    shuffled = [keep[i] for i in order]
    a, b = SIZES["pilot"], SIZES["pilot"] + SIZES["human"]
    parts = {"pilot": sorted(shuffled[:a]), "human": sorted(shuffled[a:b]), "box_only": sorted(shuffled[b:])}
    listing = "\n".join(names).encode()
    return {
        "dataset": name,
        "image_dir": cfg["image_dir"], "gt_dir": cfg["gt_dir"],
        "candidates": len(names), "candidate_names_sha256": hashlib.sha256(listing).hexdigest(),
        "seed": SPLIT_SEED + cfg["k"],
        "rule": "sorted candidate stems minus exclusions, permuted with numpy default_rng(seed); first 300 pilot, "
                "next 500 human, rest box_only; each part stored sorted by name",
        "excluded": excluded,
        "counts": {k: len(v) for k, v in parts.items()},
        **parts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="confirm the saved split files match a fresh computation")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for name in SETS:
        split = make(name)
        path = OUT / f"{name}-train-split.json"
        if args.check:
            saved = json.loads(path.read_text())
            same = all(saved[k] == split[k] for k in split)
            print(f"{path.relative_to(ROOT)}: {'matches' if same else 'DIFFERS'}")
            if not same:
                sys.exit(1)
            continue
        if path.exists():
            raise SystemExit(f"{path} exists; the split is frozen. Use --check to verify it.")
        path.write_text(json.dumps(split, indent=1) + "\n")
        print(f"{path.relative_to(ROOT)}: {split['counts']}, excluded {len(split['excluded'])}")


if __name__ == "__main__":
    main()
