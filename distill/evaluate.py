"""Evaluate an EfficientViT-SAM or SAM 3 model on a test set with the pilot's protocol (see distill/README.md).

Per image: the exact box and 15 jittered boxes (5 each at ±5/10/20%, from distill/boxes/ or the pilot's boxes file).
Per box: "top" = the highest IoU-head score among the 3 candidates (the primary output) and "single" =
multimask_output=False. IoU and boundary IoU (Cheng et al. 2021, ratio 0.02) at the image's original size,
computed on the GPU; boundary IoU matches analysis/headroom/eval_l0_headroom.biou exactly (checked by --check-cpu).
Writes runs/evaluation/eval/<tag>-<set>.json: per-image numbers and means over the full set and, for COD10K test and
NC4K, the deduplicated set (analysis/test-overlap/).

Usage: .venv/bin/python distill/evaluate.py --set cod10k-test --tag l0-original
       .venv/bin/python distill/evaluate.py --set pilot --weights runs/<run>/model.pt --tag <run>
       .venv/bin/python distill/evaluate.py --set nc4k --model sam3
       .venv/bin/python distill/evaluate.py --make-boxes cod10k-test     # once, before any evaluation
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import L0H  # noqa: E402


def make_boxes(name):
    path = C.SETS[name][3]
    if path.exists():
        raise SystemExit(f"{path} exists; boxes are drawn once")
    out = []
    for i, ip, gp in C.set_items(name):
        _, gt, _, ref = L0H.load("cod10k", ip, gp)
        if ref is None:
            raise SystemExit(f"{i}: empty mask")
        out.append({"id": i, "height": gt.shape[0], "width": gt.shape[1], "boxes": C.draw_boxes(name, i, gt)})
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"set": name, "n_images": len(out), "box_seed": C.BOX_SEED,
            "rule": "exact = tight box of the whole ground-truth mask (gt > 127); for s in 0.05/0.10/0.20, five boxes with "
                    "each coordinate moved by uniform(-s, s) * exact-box width/height, clipped to the image; generator "
                    "default_rng([box_seed, crc32(id)]) per image (the pilot's rule)"}
    path.write_text(json.dumps({**meta, "images": out}, indent=1) + "\n")
    print(f"wrote {path.relative_to(C.ROOT)}: {len(out)} images")


@torch.inference_mode()
def evaluate(model, name, limit=0, check_cpu=0, log_every=200, *, sam3=False):
    if sam3:
        pred = model
    else:
        from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
        pred = EfficientViTSamPredictor(model)
    boxes = C.load_boxes(name)
    items = C.set_items(name)[: limit or None]
    loader = ThreadPoolExecutor(2)
    load = lambda it: (it[0], *L0H.load("cod10k", it[1], it[2])[:2])  # noqa: E731
    futures = [loader.submit(load, items[k]) for k in range(min(2, len(items)))]
    recs, t0, cpu_checked = [], time.perf_counter(), 0
    for k in range(len(items)):
        slot = k % 2
        image_id, image, gt = futures[slot].result()
        if k + 2 < len(items):
            futures[slot] = loader.submit(load, items[k + 2])
        bx = boxes[image_id]
        assert np.allclose(L0H.bbox(gt), bx["0.0"][0]), image_id
        flat = [b for s in C.LEVELS for b in bx[s]]
        pred.set_image(image)
        if sam3:
            # Match the one-box SAM 3 path used for label generation and the pilot.
            m3, q3 = predict_sam3_boxes(pred, flat, True)
            m1, q1 = predict_sam3_boxes(pred, flat, False)
        else:
            box_t = torch.as_tensor(pred.apply_boxes(np.asarray(flat, dtype=float)), dtype=torch.float, device="cuda")
            m3, q3, _ = pred.predict_torch(None, None, box_t, None, True)
            m1, q1, _ = pred.predict_torch(None, None, box_t, None, False)
        sel = q3.argmax(1)
        top = m3[torch.arange(len(flat)), sel]
        single = m1[:, 0]
        gt_t = torch.from_numpy(gt).cuda()
        gt_b = C.boundary_gpu(gt_t[None])[0]
        iou_t, iou_s = C.iou_gpu(top, gt_t), C.iou_gpu(single, gt_t)
        biou_t, biou_s = C.iou_gpu(C.boundary_gpu(top), gt_b), C.iou_gpu(C.boundary_gpu(single), gt_b)
        cand_iou = C.iou_gpu(m3[0], gt_t)  # exact box, all 3 candidates (best-of-3 is an ORACLE diagnostic)
        v = lambda t: t.float().cpu().numpy().round(6).tolist()  # noqa: E731
        rec = {"id": image_id, "hw": list(gt.shape), "iou": v(iou_t), "biou": v(biou_t), "single_iou": v(iou_s),
               "single_biou": v(biou_s), "selected": sel.cpu().tolist(), "quality": v(q3.max(1).values),
               "single_quality": v(q1[:, 0]), "exact_candidate_ious": v(cand_iou)}
        if cpu_checked < check_cpu:  # boundary IoU on the CPU with the pilot's function, for the exact box
            g = L0H.boundary(gt)
            for name_, m, got in (("top", top[0], rec["biou"][0]), ("single", single[0], rec["single_biou"][0])):
                ref_ = L0H.biou(g, m.cpu().numpy())
                if abs(ref_ - got) > 1e-6:
                    raise RuntimeError(f"{image_id} {name_}: GPU boundary IoU {got} != CPU {ref_}")
            cpu_checked += 1
        recs.append(rec)
        if (k + 1) % log_every == 0 or k + 1 == len(items):
            el = time.perf_counter() - t0
            print(f"{name} {k + 1}/{len(items)}: exact top {np.mean([r['iou'][0] for r in recs]):.4f} "
                  f"({el / (k + 1):.3f} s/img)", flush=True)
    return recs, time.perf_counter() - t0


def predict_sam3_boxes(pred, boxes, multimask):
    masks, scores = [], []
    for box in boxes:
        m, q, _ = pred.predict(box, multimask)
        masks.append(m)
        scores.append(q)
    return torch.stack(masks), torch.stack(scores)


def summarize(recs, keep=None):
    rs = [r for r in recs if keep is None or r["id"] in keep]
    out = {"n_images": len(rs)}
    for key in ("iou", "biou", "single_iou", "single_biou"):
        a = np.array([r[key] for r in rs])  # [images, 16]
        out[key] = {"exact": float(a[:, 0].mean())}
        for j, s in enumerate(C.LEVELS[1:]):
            out[key][f"jitter_{s}"] = float(a[:, 1 + 5 * j: 6 + 5 * j].mean())
    out["best_of_3_iou_exact_ORACLE"] = float(np.mean([max(r["exact_candidate_ious"]) for r in rs]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(C.SETS))
    ap.add_argument("--weights", type=Path, help="fine-tuned weights (default: the released model)")
    ap.add_argument("--model", choices=["l0", "l1", "l2", "sam3"], default="l0")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check-cpu", type=int, default=20, help="images whose boundary IoU is re-checked on the CPU")
    ap.add_argument("--out", type=Path, default=C.ROOT / "runs/evaluation/eval")
    ap.add_argument("--make-boxes", choices=[s for s in C.SETS if s != "pilot"])
    args = ap.parse_args()
    if args.make_boxes:
        return make_boxes(args.make_boxes)
    torch.manual_seed(0)
    teacher = args.model == "sam3"
    teacher_info = {}
    if teacher:
        if args.weights:
            ap.error("--model sam3 uses the pinned teacher checkpoint")
        sys.path.insert(0, str(C.ROOT / "analysis/pilot"))
        from sam3_compat import Sam3BoxPredictor, load_sam3
        sam3_model, processor, teacher_info = load_sam3("cuda", verify_checksum=True)
        model = Sam3BoxPredictor(sam3_model, processor)
    else:
        model = C.load_l0(args.weights, name=args.model)
    recs, secs = evaluate(model, args.set, args.limit, args.check_cpu, sam3=teacher)
    tag = args.tag or (f"{args.model}-original" if not args.weights else args.weights.parent.name)
    keep = C.dedup_ids(args.set)
    out = {"set": args.set, "tag": tag, "model": args.model,
           "weights": str(args.weights) if args.weights else f"released {args.model.upper()}",
           "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest() if args.weights else None,
           "boxes_file": str(C.SETS[args.set][3].relative_to(C.ROOT)), "limit": args.limit or None,
           "seconds": secs, "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
           "summary_full": summarize(recs),
           "summary_dedup": summarize(recs, set(r["id"] for r in recs) - keep) if keep else None,
           "records": recs}
    if teacher:
        out.update(weights=teacher_info["checkpoint"], weights_sha256=teacher_info["checkpoint_sha256_expected"],
                   sam3_commit=teacher_info["sam3_commit"], precision=teacher_info["precision"])
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{tag}-{args.set}{f'-limit{args.limit}' if args.limit else ''}.json"
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(out) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps({"full": out["summary_full"], "dedup": out["summary_dedup"]}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
