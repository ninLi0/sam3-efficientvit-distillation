"""Make the SAM 3 teacher labels for the COD10K training split (see analysis/pilot/README.md).

For every image in splits/cod10k-train-split.json (300 pilot + 500 human + 2,238 box-only = 3,038):
  prompt  SAM 3 receives a box prompt. The human mask supplies the box and
          serves as the reference for scoring the generated label.
  label   SAM 3's single mask (multimask_output=False with SAM 3's defaults: the 0.98 stability fallback and
          hole filling), through analysis/pilot/sam3_compat.py with bfloat16 autocast, as validated by the
          CUDA cross-check.
Outputs (data/, not in git), in OUT (default data/teacher/sam3-cod10k):
  masks/<id>.png   the binary label at the image's original size (0 or 255)
  logits/<id>.npz  lowres: float32 [288, 288], SAM 3's mask logits after hole filling, before upsampling.
                   F.interpolate(lowres[None, None], (H, W), mode="bilinear", align_corners=False) is SAM 3's
                   full-size logits, and "> 0" is the label; checked exactly on the GPU for every image.
                   Also hw, box, score (SAM 3's predicted IoU of the single mask).
  records.jsonl    one line per image (also the resume log)
A separate JSON summary records per-image label agreement with the human masks.

Usage: .venv/bin/python distill/make_teacher_labels.py [--limit N --out tmp/teacher-test]
"""
import argparse
import hashlib
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis/pilot"))
sys.path.insert(0, str(ROOT / "analysis/headroom"))
import eval_l0_headroom as L0  # noqa: E402  (the pilot's loader, box rule and metrics)
import sam3_compat  # noqa: E402

SPLIT = ROOT / "splits/cod10k-train-split.json"
PARTS = ("pilot", "human", "box_only")


class Capture:
    """Wraps SAM 3's postprocess_masks (hole filling + upsampling) to keep the hole-filled low-res logits.
    The wrapper recomputes the hole filling exactly as SAM 3 does, then checks that upsampling it gives
    SAM 3's own output bit for bit; SAM 3's output is what is returned."""

    def __init__(self, transforms):
        self.t, self.orig = transforms, transforms.postprocess_masks
        self.filled = None
        transforms.postprocess_masks = self

    def __call__(self, masks, orig_hw):
        out = self.orig(masks, orig_hw)
        from sam3.perflib.connected_components import connected_components
        m = masks.float()
        if self.t.max_hole_area > 0:
            labels, areas = connected_components((m.flatten(0, 1).unsqueeze(1) <= self.t.mask_threshold).to(torch.uint8))
            is_hole = ((labels > 0) & (areas <= self.t.max_hole_area)).reshape_as(m)
            m = torch.where(is_hole, self.t.mask_threshold + 10.0, m)
        assert self.t.max_sprinkle_area == 0
        if not torch.equal(F.interpolate(m, orig_hw, mode="bilinear", align_corners=False), out):
            raise RuntimeError("recomputed hole filling does not reproduce SAM 3's postprocess_masks")
        self.filled = m
        return out


def png_bytes(mask):
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def project_git_head():
    """Return the checkout's commit when the project has its own Git metadata."""
    if not (ROOT / ".git").exists():
        return None
    try:
        result = subprocess.run(["git", "--git-dir", str(ROOT / ".git"), "rev-parse", "--verify", "HEAD^{commit}"],
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data/teacher/sam3-cod10k")
    ap.add_argument("--limit", type=int, default=0, help="first N images per part (tests)")
    ap.add_argument("--summary", type=Path, default=ROOT / "runs/teacher-labels/summary.json")
    args = ap.parse_args()
    if args.limit and args.summary == ap.get_default("summary"):
        args.summary = args.out / "summary.json"  # test runs never overwrite the real summary

    split = json.loads(SPLIT.read_text())
    items = [(i, p) for p in PARTS for i in (split[p][: args.limit] if args.limit else split[p])]
    pilot_boxes = {r["id"]: r["boxes"]["0.0"][0] for r in json.loads((ROOT / "analysis/pilot/boxes-cod10k.json").read_text())["images"]}
    (args.out / "masks").mkdir(parents=True, exist_ok=True)
    (args.out / "logits").mkdir(parents=True, exist_ok=True)
    log = args.out / "records.jsonl"
    done = {json.loads(line)["id"] for line in log.read_text().splitlines()} if log.exists() else set()

    model, processor, info = sam3_compat.load_sam3("cuda")
    pred = sam3_compat.Sam3BoxPredictor(model, processor)
    cap = Capture(pred.inst._transforms)
    meta = {"git_head": project_git_head(),
            "device": torch.cuda.get_device_name(0), **info,
            "rule": "exact box = tight box of the whole human mask; SAM 3 single mask (multimask_output=False, SAM 3 "
                    "defaults), bfloat16 autocast; label = full-size logits > 0",
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if not (args.out / "run.json").exists():
        (args.out / "run.json").write_text(json.dumps(meta, indent=1) + "\n")
    elif json.loads((args.out / "run.json").read_text())["sam3_commit"] != info["sam3_commit"]:
        raise SystemExit("resuming with a different SAM 3 setup; start a new output folder")

    t_start, n_new = time.perf_counter(), 0
    with log.open("a") as f:
        for k, (name, part) in enumerate(items):
            if name in done:
                continue
            ip = ROOT / split["image_dir"] / f"{name}.jpg"
            gp = ROOT / split["gt_dir"] / f"{name}.png"
            image, gt, _, box = L0.load("cod10k", ip, gp)
            if name in pilot_boxes:
                assert np.allclose(box, pilot_boxes[name]), (name, box, pilot_boxes[name])
            t0 = time.perf_counter()
            pred.set_image(image)
            logits, score, _ = pred.predict(box, False, return_logits=True)
            score = float(score[0])
            full = logits[0]
            label = full > 0  # sam1_task_predictor's mask_threshold is 0.0
            lowres = cap.filled[0, 0].float()
            again = F.interpolate(lowres[None, None], tuple(gt.shape), mode="bilinear", align_corners=False)[0, 0] > 0
            if not torch.equal(again, label):
                raise RuntimeError(f"{name}: saved logits do not reproduce the label")
            top_masks, top_q, _ = pred.predict(box, True)
            top = top_masks[int(top_q.argmax())]
            torch.cuda.synchronize()
            secs = time.perf_counter() - t0
            gt_t = torch.from_numpy(gt).cuda()
            lab = label.cpu().numpy()
            pb = png_bytes(lab)
            (args.out / "masks" / f"{name}.png").write_bytes(pb)
            buf = io.BytesIO()
            np.savez_compressed(buf, lowres=lowres.cpu().numpy().astype(np.float32), hw=np.array(gt.shape),
                                box=np.asarray(box, dtype=np.float32), score=np.float32(score))
            (args.out / "logits" / f"{name}.npz").write_bytes(buf.getvalue())
            rec = {"id": name, "part": part, "hw": list(gt.shape), "box": [float(x) for x in box],
                   "score": score, "single_equals_top": bool(torch.equal(label, top)),
                   "fg_fraction": float(lab.mean()), "human_fg_fraction": float(gt.mean()),
                   "iou_vs_human": L0.scores(label, gt_t, None), "seconds": secs,
                   "mask_png_sha256": hashlib.sha256(pb).hexdigest(),
                   "logits_npz_sha256": hashlib.sha256(buf.getvalue()).hexdigest()}
            rec["biou_vs_human"] = L0.biou(L0.boundary(gt), lab)
            f.write(json.dumps(rec) + "\n"); f.flush()
            n_new += 1
            if n_new <= 3 or n_new % 100 == 0 or k == len(items) - 1:
                el = time.perf_counter() - t_start
                print(f"{k + 1}/{len(items)} {part:8s} IoU vs human {rec['iou_vs_human']:.3f} "
                      f"({el / n_new:.2f} s/img, ETA {el / n_new * (len(items) - k - 1) / 60:.1f} min)", flush=True)

    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(recs) == len({r["id"] for r in recs}) == len(items), "missing or duplicate records"
    per_part = {}
    for p in PARTS:
        rs = [r for r in recs if r["part"] == p]
        iou = np.array([r["iou_vs_human"] for r in rs])
        per_part[p] = {"n": len(rs), "mean_iou_vs_human": float(iou.mean()), "median_iou_vs_human": float(np.median(iou)),
                       "share_below_0.5": float((iou < 0.5).mean()), "share_below_0.8": float((iou < 0.8).mean()),
                       "mean_biou_vs_human": float(np.mean([r["biou_vs_human"] for r in rs])),
                       "share_single_equals_top": float(np.mean([r["single_equals_top"] for r in rs])),
                       "mean_seconds": float(np.mean([r["seconds"] for r in rs]))}
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out = {**meta, "out_dir": str(args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out),
           "n_images": len(recs), "per_part": per_part, "records": recs}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(per_part, indent=1))
    print("wrote", args.summary)


if __name__ == "__main__":
    main()
