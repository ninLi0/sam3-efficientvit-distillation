"""Frozen EfficientViT-SAM-L0 headroom check on several datasets. No training.

Use one reference box and five jittered boxes at each of 5%, 10%, and 20%.
Jitter each edge independently and clip the coordinates to the image.

Rank the three candidate masks by the model's predicted quality. The
best_of_3 diagnostic uses ground truth to estimate the ranking ceiling.

Reference boxes:
  pets  - definite-foreground box padded 5% per side;
          IoU ignores trimap "unknown" pixels; boundary IoU is not computed because the
          boundary band is exactly the unlabelled region.
  HQ    - tight box of the binary ground-truth mask (HQ-SAM's protocol); IoU and boundary
          IoU over all pixels at original resolution.
  cod10k - same as HQ (one tight box around the whole binary mask, even when it has several
          separate parts). Images: the COD10K-CAM-* files of SINet's TrainDataset (COD10K
          train split; the CAMO "camourflage_*" files in the same folder are excluded),
          sorted by name, then a seeded random order; --limit N keeps the first N.

Usage: .venv/bin/python analysis/headroom/eval_l0_headroom.py --dataset dis_vd [--limit N]
       .venv/bin/python analysis/headroom/eval_l0_headroom.py --dataset cod10k --limit 1000 [--cod10k-root DIR]
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/headroom"
sys.path.insert(0, str(ROOT / "vendor/efficientvit"))
# Import EfficientViT in main() so other scripts can reuse the loaders and metrics.

Image.MAX_IMAGE_PIXELS = None  # DIS5K contains very large, trusted-format JPEGs
LEVELS = [0.0, 0.05, 0.10, 0.20]
SEED = 20261119
HQ = ROOT / "data/hqseg"
HQ_SETS = {
    # name: (image dir, mask dir) - same folders HQ-SAM's train.py uses for validation
    "dis_vd": ("DIS5K/DIS-VD/im", "DIS5K/DIS-VD/gt"),
    "coift": ("thin_object_detection/COIFT/images", "thin_object_detection/COIFT/masks"),
    "hrsod": ("thin_object_detection/HRSOD/images", "thin_object_detection/HRSOD/masks_max255"),
    "thin_te": ("thin_object_detection/ThinObject5K/images_test", "thin_object_detection/ThinObject5K/masks_test"),
}
# SINet's TrainDataset.zip, extracted so that <root>/TrainDataset/{Imgs,GT} exist.
COD10K_ROOT = ROOT / "data/cod10k"
COD10K_PREFIX = "COD10K-CAM-"  # the same folder also holds 1,000 CAMO images named camourflage_*
COD10K_EXPECTED = 3040


def bbox(mask):
    ys, xs = np.where(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)


def clip_box(b, w, h):
    b = b.copy()
    b[[0, 2]] = b[[0, 2]].clip(0, w)
    b[[1, 3]] = b[[1, 3]].clip(0, h)
    return b


def boundary(mask, ratio=0.02):
    """Boundary band of Cheng et al. (2021) Boundary IoU: mask minus its erosion by d pixels,
    d = ratio * image diagonal. Erosion by a (2d+1) square == chessboard distance to the
    nearest background pixel (image border counts as background) greater than d."""
    h, w = mask.shape
    d = max(1, int(round(ratio * np.sqrt(h * h + w * w))))
    m = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(m, cv2.DIST_C, 3)[1:-1, 1:-1]
    return mask & ~(dist > d)


def biou(gt_b, pred):
    pb = boundary(pred)
    union = (gt_b | pb).sum()
    return float((gt_b & pb).sum() / union) if union else 1.0


def pet_items(limit):
    d = ROOT / "data/oxford-iiit-pet"
    names = [line.split()[0] for line in (d / "annotations/trainval.txt").read_text().splitlines()]
    invalid = {r["id"] for r in json.loads((ROOT / "analysis/headroom/pets/invalid-trimaps.json").read_text())}
    rng = np.random.default_rng(SEED + 10)
    names = [n for n in rng.permutation(names) if n not in invalid][:limit]
    return [(str(n), d / "images" / f"{n}.jpg", d / "annotations/trimaps" / f"{n}.png") for n in names]


def with_masks(images, gt_dir):
    items = [(p.stem, p, gt_dir / f"{p.stem}.png") for p in images]
    missing = [i for i in items if not i[2].exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images lack masks, e.g. {missing[0]}")
    return items


def hq_items(name, limit):
    im_dir, gt_dir = (HQ / p for p in HQ_SETS[name])
    items = with_masks(sorted(im_dir.glob("*.jpg")), gt_dir)
    return items[:limit] if limit else items


def cod10k_dir(root):
    """The extracted TrainDataset folder (the one holding Imgs/ and GT/) under root: tries
    root/TrainDataset, then root itself, then root/*/TrainDataset (which also covers a doubly
    nested root/TrainDataset/TrainDataset). Exits with a listing of root if none matches."""
    root = Path(root)
    usable = lambda d: (d / "Imgs").is_dir() and (d / "GT").is_dir()  # noqa: E731
    if not root.is_dir():
        raise SystemExit(f"COD10K root {root} does not exist. Extract SINet's TrainDataset.zip so that "
                         f"{root}/TrainDataset/Imgs and {root}/TrainDataset/GT exist, or pass --cod10k-root.")
    for d in (root / "TrainDataset", root):
        if usable(d):
            return d
    # Skip archive metadata directories such as __MACOSX.
    found = [d for d in sorted(root.glob("*/TrainDataset")) if not d.parent.name.startswith(("__", ".")) and usable(d)]
    if len(found) == 1:
        return found[0]
    if found:
        raise SystemExit(f"several COD10K TrainDataset folders under {root}; pass --cod10k-root to pick one:\n  "
                         + "\n  ".join(map(str, found)))
    seen = []
    for p in sorted(root.iterdir()):
        seen.append(p.name + ("/" if p.is_dir() else ""))
        if p.is_dir():
            seen += [f"{p.name}/{q.name}/" for q in sorted(p.iterdir()) if q.is_dir()]
    shown = seen[:40] + ([f"... and {len(seen) - 40} more"] if len(seen) > 40 else [])
    raise SystemExit(f"no TrainDataset folder with Imgs/ and GT/ under {root} (looked at {root}/TrainDataset, "
                     f"{root}, {root}/*/TrainDataset). Found:\n  " + ("\n  ".join(shown) or "(empty folder)"))


def cod10k_items(root, limit):
    """COD10K-CAM-* images only, sorted by file name, then put in a fixed random order;
    --limit N keeps the first N (so a smaller sample is always a subset of a larger one)."""
    d = cod10k_dir(root)
    images = sorted((p for p in (d / "Imgs").glob("*.jpg") if p.stem.startswith(COD10K_PREFIX)), key=lambda p: p.name)
    if not images:
        raise SystemExit(f"no {COD10K_PREFIX}*.jpg images in {d / 'Imgs'}")
    if len(images) != COD10K_EXPECTED:
        print(f"warning: {len(images)} {COD10K_PREFIX}*.jpg images in {d / 'Imgs'}, expected {COD10K_EXPECTED}; "
              "the random sample differs from one drawn on the full set", file=sys.stderr, flush=True)
    items = with_masks(images, d / "GT")
    items = [items[i] for i in np.random.default_rng(SEED + 20).permutation(len(items))]
    d = d.resolve()
    subset = {"source_dir": str(d.relative_to(ROOT) if d.is_relative_to(ROOT) else d), "candidates": len(items),
              "rule": f"{COD10K_PREFIX}* images sorted by name, permuted with default_rng(seed + 20), first N"}
    return (items[:limit] if limit else items), subset


def gt_components(gt):
    """8-connected foreground components: all of them, and those holding >= 1% of the mask."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    return int(len(areas)), int((areas >= 0.01 * areas.sum()).sum())


def load(dataset, image_path, gt_path):
    raw = Image.open(image_path)
    gt_size = Image.open(gt_path).size
    if raw.size != gt_size and ImageOps.exif_transpose(raw).size == gt_size:
        # 4 HR-SOD photos are stored sideways with EXIF orientation 6; their masks were drawn
        # on the rotated view. Rotate only when that is what makes image and mask agree.
        raw = ImageOps.exif_transpose(raw)
    image = np.array(raw.convert("RGB"))
    if dataset == "pets":
        t = np.array(Image.open(gt_path))
        gt, valid = t == 1, t != 3
        b = bbox(gt)
        bw, bh = b[2] - b[0], b[3] - b[1]
        ref = clip_box(b + np.array([-0.05 * bw, -0.05 * bh, 0.05 * bw, 0.05 * bh]), gt.shape[1], gt.shape[0])
    else:
        gt = np.array(Image.open(gt_path).convert("L")) > 127
        valid = None
        ref = bbox(gt) if gt.any() else None
    return image, gt, valid, ref


def scores(pred, gt_t, valid_t):
    if valid_t is not None:
        tp = (pred & gt_t & valid_t).sum()
        union = ((pred | gt_t) & valid_t).sum()
    else:
        tp = (pred & gt_t).sum()
        union = (pred | gt_t).sum()
    return float(tp) / float(union) if union else 1.0


def resolution_ceiling(gt, valid):
    """Approximate best IoU/BIoU for any mask produced on SAM's 256x256 low-resolution grid
    (the image's long side spans 256 cells), upsampled bilinearly and thresholded."""
    h, w = gt.shape
    s = 256 / max(h, w)
    low = cv2.resize(gt.astype(np.float32), (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    up = cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    v = valid if valid is not None else np.ones_like(gt)
    iou = float((up & gt & v).sum() / max(1, ((up | gt) & v).sum()))
    return up, iou


def summarize(records, key, levels):
    rng = np.random.default_rng(SEED + 2)
    ix = rng.integers(0, len(records), (10000, len(records)))
    out = {}
    clean = np.array([r["levels"]["0.0"][key] for r in records])
    for s in levels:
        a = np.array([r["levels"][str(s)][key] for r in records])
        drop = clean - a
        out[str(s)] = {
            "mean": float(a.mean()),
            "median": float(np.median(a)),
            "p10": float(np.quantile(a, 0.1)),
            "share_above_0.95": float((a > 0.95).mean()),
            "mean_ci95": np.quantile(a[ix].mean(1), [0.025, 0.975]).tolist(),
            "drop_from_clean": float(drop.mean()),
            "drop_ci95": np.quantile(drop[ix].mean(1), [0.025, 0.975]).tolist(),
        }
    return out


def summarize_scalar(records, key):
    a = np.array([r[key] for r in records])
    ix = np.random.default_rng(SEED + 3).integers(0, len(a), (10000, len(a)))
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "mean_ci95": np.quantile(a[ix].mean(1), [0.025, 0.975]).tolist()}


def main():
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
    from efficientvit.sam_model_zoo import create_sam_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["pets", *HQ_SETS, "cod10k"])
    ap.add_argument("--limit", type=int, default=0, help="pets: sample size (default 1000); cod10k: size of a "
                    "seeded random sample (default: all); other HQ sets: first N images")
    ap.add_argument("--cod10k-root", type=Path, default=COD10K_ROOT,
                    help="folder holding the extracted SINet TrainDataset/ (default: data/cod10k)")
    args = ap.parse_args()
    is_pets = args.dataset == "pets"
    is_cod = args.dataset == "cod10k"
    if is_pets:
        items = pet_items(args.limit or 1000)
    elif is_cod:
        items, subset = cod10k_items(args.cod10k_root, args.limit)
    else:
        items = hq_items(args.dataset, args.limit)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(SEED)
    ckpt = ROOT / "data/checkpoints/efficientvit_sam_l0.pt"
    model = create_sam_model("l0", pretrained=True, weight_url=str(ckpt)).to(device).eval()
    predictor = EfficientViTSamPredictor(model)
    rng = np.random.default_rng(SEED + 1)

    records, skipped = [], []
    start = time.perf_counter()
    for idx, (name, image_path, gt_path) in enumerate(items):
        image, gt, valid, ref = load(args.dataset, image_path, gt_path)
        if ref is None:
            skipped.append({"id": name, "reason": "empty ground-truth mask"})
            continue
        if image.shape[:2] != gt.shape:
            skipped.append({"id": name, "reason": f"image {image.shape[:2]} vs mask {gt.shape}"})
            continue
        h, w = gt.shape
        t0 = time.perf_counter()
        predictor.set_image(image)
        gt_t = torch.from_numpy(gt).to(device)
        valid_t = torch.from_numpy(valid).to(device) if valid is not None else None
        gt_b = None if is_pets else boundary(gt)

        def run(box, multimask=True):
            box_t = torch.as_tensor(predictor.apply_boxes(box), dtype=torch.float, device=device)
            masks, quality, _ = predictor.predict_torch(None, None, box_t, None, multimask)
            return masks[0], quality[0]

        rec = {"id": name, "height": h, "width": w, "object_fraction": float(gt.mean()),
               "reference_box": ref.tolist(), "levels": {}}
        if is_cod:
            rec["gt_components"], rec["gt_components_1pct"] = gt_components(gt)
        for s in LEVELS:
            runs = []
            for _ in range(1 if s == 0 else 5):
                bw, bh = ref[2] - ref[0], ref[3] - ref[1]
                box = clip_box(ref + rng.uniform(-s, s, 4) * np.array([bw, bh, bw, bh]), w, h)
                masks, quality = run(box)
                chosen = int(quality.argmax())
                pred = masks[chosen]
                r = {"box": box.tolist(), "iou": scores(pred, gt_t, valid_t),
                     "quality_score": float(quality[chosen]), "selected": chosen}
                if gt_b is not None:
                    r["biou"] = biou(gt_b, pred.cpu().numpy())
                if s == 0:
                    # Diagnostics on the clean box only.
                    ious = [scores(masks[i], gt_t, valid_t) for i in range(masks.shape[0])]
                    best = int(np.argmax(ious))
                    rec["best_of_3_iou"] = ious[best]  # ORACLE: uses ground truth to pick
                    single, _ = run(box, multimask=False)
                    rec["single_mask_iou"] = scores(single[0], gt_t, valid_t)
                    if gt_b is not None:
                        rec["best_of_3_biou"] = biou(gt_b, masks[best].cpu().numpy())
                        rec["single_mask_biou"] = biou(gt_b, single[0].cpu().numpy())
                runs.append(r)
            rec["levels"][str(s)] = {"runs": runs, "iou": float(np.mean([x["iou"] for x in runs]))}
            if gt_b is not None:
                rec["levels"][str(s)]["biou"] = float(np.mean([x["biou"] for x in runs]))
        up, rec["resolution_ceiling_iou"] = resolution_ceiling(gt, valid)
        if gt_b is not None:
            rec["resolution_ceiling_biou"] = biou(gt_b, up)
        rec["seconds"] = time.perf_counter() - t0
        records.append(rec)
        if (idx + 1) % 25 == 0 or idx + 1 == len(items):
            m = np.mean([x["levels"]["0.0"]["iou"] for x in records])
            print(f"{args.dataset} {idx + 1}/{len(items)} running clean mIoU={m:.4f} "
                  f"({time.perf_counter() - start:.0f}s)", flush=True)

    sizes = np.array([max(r["height"], r["width"]) for r in records])
    summary = {
        "dataset": args.dataset,
        "n_images": len(records),
        "skipped": skipped,
        "reference_box": "definite-foreground box + 5% padding per side" if is_pets else "tight ground-truth box",
        "selection": "3 candidates, highest predicted quality; best_of_3 is a ground-truth oracle diagnostic",
        "device": device, "precision": "float32", "torch": torch.__version__,
        "checkpoint_sha256": hashlib.file_digest(ckpt.open("rb"), "sha256").hexdigest(),
        "source_commit": subprocess.check_output(["git", "-C", str(ROOT / "vendor/efficientvit"), "rev-parse", "HEAD"], text=True).strip(),
        "seed": SEED,
        "wall_seconds": time.perf_counter() - start,
        "long_side_pixels": {"median": float(np.median(sizes)), "min": int(sizes.min()), "max": int(sizes.max())},
        "median_object_fraction": float(np.median([r["object_fraction"] for r in records])),
        "iou": summarize(records, "iou", LEVELS),
        "clean_diagnostics": {k: summarize_scalar(records, k) for k in
                              ["single_mask_iou", "best_of_3_iou", "resolution_ceiling_iou"]},
    }
    if not is_pets:
        summary["biou"] = summarize(records, "biou", LEVELS)
        summary["clean_diagnostics"].update({k: summarize_scalar(records, k) for k in
                                             ["single_mask_biou", "best_of_3_biou", "resolution_ceiling_biou"]})
    if is_cod:
        parts = {k: [r["levels"]["0.0"]["iou"] for r in records if (r["gt_components_1pct"] > 1) == k] for k in (False, True)}
        summary["subset"] = subset
        summary["gt_parts"] = {
            "rule": "8-connected ground-truth components holding >= 1% of the mask; one tight box still covers all of them",
            "images_with_several_parts": len(parts[True]),
            "clean_iou_mean_one_part": float(np.mean(parts[False])) if parts[False] else None,
            "clean_iou_mean_several_parts": float(np.mean(parts[True])) if parts[True] else None,
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"results-{args.dataset}.json").write_text(json.dumps({**summary, "records": records}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
