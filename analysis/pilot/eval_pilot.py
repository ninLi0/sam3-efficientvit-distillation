"""SAM 3 pilot (analysis/pilot/PILOT-PLAN.md): L0, SAM 2.1-L and SAM 3 on the 300 pilot images of each
domain, with the same stored boxes and scoring functions as the initial L0 evaluation.

  boxes    draw and store the boxes for a domain's pilot images (once; every model then reads them)
  run      evaluate one model on one domain, from the stored boxes
  compare  paired comparisons and the domain choice, from the saved results

Box rule (as in analysis/headroom/eval_l0_headroom.py): the exact box is the tight box around the whole
ground-truth mask; for each strength s in {0.05, 0.10, 0.20}, five boxes whose four coordinates move by
uniform(-s, s) times the exact box's width/height, clipped to the image. Here each image draws from its own
generator, default_rng([BOX_SEED, crc32(id)]), so any subset of images gets the same boxes.

Per box and model: "top" = 3 candidates, keep the highest predicted score (L0's evaluation rule); "single" =
multimask_output=False with the model's own defaults (SAM 2.1 and SAM 3 fall back to the best multimask
candidate when the single mask is unstable; L0's original SAM decoder has no such fallback). Clean box only:
best-of-3 picked with the ground truth (ORACLE). IoU over all pixels at original resolution; boundary IoU as
in Cheng et al. (2021) with ratio 0.02.

Usage: .venv/bin/python analysis/pilot/eval_pilot.py boxes --domain cod10k
       .venv/bin/python analysis/pilot/eval_pilot.py run --domain cod10k --model sam3 [--limit N] [--device cpu]
           [--save-masks DIR] [--tag NAME]
       .venv/bin/python analysis/pilot/eval_pilot.py compare [--input results/pilot]
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # before torch is imported

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis/headroom"))
import eval_l0_headroom as L0  # noqa: E402

LEVELS = [0.0, 0.05, 0.10, 0.20]
N_JITTER = 5
BOX_SEED = 20261120
N_BOOT = 10000
DOMAINS = {"cod10k": "splits/cod10k-train-split.json", "dis5k": "splits/dis5k-train-split.json"}
MODELS = ("l0", "sam21", "sam3")


def split_items(domain):
    s = json.loads((ROOT / DOMAINS[domain]).read_text())
    return [(i, ROOT / s["image_dir"] / f"{i}.jpg", ROOT / s["gt_dir"] / f"{i}.png") for i in s["pilot"]]


def boxes_path(domain):
    return HERE / f"boxes-{domain}.json"


def make_boxes(domain):
    path = boxes_path(domain)
    if path.exists():
        raise SystemExit(f"{path} exists; boxes are drawn once")
    out = []
    for name, ip, gp in split_items(domain):
        image, gt, valid, ref = L0.load(domain, ip, gp)
        assert valid is None and ref is not None and image.shape[:2] == gt.shape, name
        h, w = gt.shape
        rng = np.random.default_rng([BOX_SEED, zlib.crc32(name.encode())])
        bw, bh = ref[2] - ref[0], ref[3] - ref[1]
        levels = {"0.0": [ref.tolist()]}
        for s in LEVELS[1:]:
            levels[str(s)] = [L0.clip_box(ref + rng.uniform(-s, s, 4) * np.array([bw, bh, bw, bh]), w, h).tolist()
                              for _ in range(N_JITTER)]
        comps, comps1 = L0.gt_components(gt)
        out.append({"id": name, "height": h, "width": w, "object_fraction": float(gt.mean()),
                    "gt_components": comps, "gt_components_1pct": comps1, "boxes": levels})
    meta = {"domain": domain, "split": DOMAINS[domain], "n_images": len(out), "box_seed": BOX_SEED,
            "rule": "exact = tight box of the whole ground-truth mask (gt > 127); for s in 0.05/0.10/0.20, five boxes "
                    "with each coordinate moved by uniform(-s, s) * exact-box width/height, clipped to the image; "
                    "generator default_rng([box_seed, crc32(id)]) per image"}
    path.write_text(json.dumps({**meta, "images": out}, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)}: {len(out)} images")


# ----------------------------------------------------------------------------------------------- models
class L0Model:
    name = "EfficientViT-SAM-L0 (released checkpoint)"

    def __init__(self, device):
        sys.path.insert(0, str(ROOT / "vendor/efficientvit"))
        from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
        from efficientvit.sam_model_zoo import create_sam_model
        self.ckpt = ROOT / "data/checkpoints/efficientvit_sam_l0.pt"
        model = create_sam_model("l0", pretrained=True, weight_url=str(self.ckpt)).to(device).eval()
        self.p, self.device = EfficientViTSamPredictor(model), device
        self.info = {"checkpoint": str(self.ckpt.relative_to(ROOT)), "source_commit": git_head(ROOT / "vendor/efficientvit"),
                     "parameters_total_M": sum(x.numel() for x in model.parameters()) / 1e6}

    def set_image(self, image):
        self.p.set_image(image)

    def predict(self, box, multimask):
        box_t = torch.as_tensor(self.p.apply_boxes(np.asarray(box, dtype=float)), dtype=torch.float, device=self.device)
        masks, quality, _ = self.p.predict_torch(None, None, box_t, None, multimask)
        return masks[0], quality[0]


class Sam21Model:
    name = "SAM 2.1 Hiera-Large (official image predictor)"

    def __init__(self, device):
        sys.path.insert(0, str(ROOT / "vendor/sam2"))
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.ckpt = ROOT / "data/checkpoints/sam2.1_hiera_large.pt"
        model = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", str(self.ckpt), device=device)
        self.p = SAM2ImagePredictor(model)
        assert self.p.model.sam_mask_decoder.dynamic_multimask_via_stability
        self.info = {"checkpoint": str(self.ckpt.relative_to(ROOT)), "source_commit": git_head(ROOT / "vendor/sam2"),
                     "config": "configs/sam2.1/sam2.1_hiera_l.yaml",
                     "parameters_total_M": sum(x.numel() for x in model.parameters()) / 1e6}

    def set_image(self, image):
        self.p.set_image(image)

    def predict(self, box, multimask):
        _, _, _, unnorm_box = self.p._prep_prompts(None, None, np.asarray(box, dtype=np.float32), None, True)
        masks, quality, _ = self.p._predict(None, None, unnorm_box, None, multimask_output=multimask)
        return masks[0], quality[0]


class Sam3Model:
    name = "SAM 3 (official interactive 'SAM 1 task' path, predict_inst)"

    def __init__(self, device):
        sys.path.insert(0, str(HERE))
        import sam3_compat
        model, processor, self.info = sam3_compat.load_sam3(device)
        self.ckpt = sam3_compat.CKPT
        self.p = sam3_compat.Sam3BoxPredictor(model, processor)
        dec = self.p.inst.model.sam_mask_decoder
        self.info.update({"dynamic_multimask_via_stability": bool(dec.dynamic_multimask_via_stability),
                          "max_hole_area": float(self.p.inst._transforms.max_hole_area),
                          "max_sprinkle_area": float(self.p.inst._transforms.max_sprinkle_area),
                          "mask_threshold": float(self.p.inst.mask_threshold)})

    def set_image(self, image):
        self.p.set_image(image)

    def predict(self, box, multimask):
        masks, quality, _ = self.p.predict(box, multimask)
        return masks, quality


BUILDERS = {"l0": L0Model, "sam21": Sam21Model, "sam3": Sam3Model}


def git_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


# ------------------------------------------------------------------------------------------------- run
def prefetch(domain, image_path, gt_path):
    image, gt, valid, ref = L0.load(domain, image_path, gt_path)
    return image, gt, L0.boundary(gt)


def run(args):
    boxes = json.loads(boxes_path(args.domain).read_text())
    images = boxes["images"]
    if args.ids:
        want = set(args.ids.split(","))
        images = [r for r in images if r["id"] in want]
    if args.limit:
        images = images[: args.limit]
    paths = {i: (ip, gp) for i, ip, gp in split_items(args.domain)}
    device = args.device
    torch.manual_seed(BOX_SEED)
    t_load = time.perf_counter()
    model = BUILDERS[args.model](device)
    t_load = time.perf_counter() - t_load
    ckpt_sha = hashlib.file_digest(model.ckpt.open("rb"), "sha256").hexdigest()
    print(f"{args.model} on {device}: loaded in {t_load:.0f}s; {model.info.get('parameters_total_M', 0):.1f}M params",
          flush=True)
    if args.save_masks:
        args.save_masks.mkdir(parents=True, exist_ok=True)

    pool, loader = ThreadPoolExecutor(6), ThreadPoolExecutor(1)
    records, start = [], time.perf_counter()
    nxt = loader.submit(prefetch, args.domain, *paths[images[0]["id"]])
    for idx, rb in enumerate(images):
        image, gt, gt_b = nxt.result()
        if idx + 1 < len(images):
            nxt = loader.submit(prefetch, args.domain, *paths[images[idx + 1]["id"]])
        assert gt.shape == (rb["height"], rb["width"]) and np.allclose(L0.bbox(gt), rb["boxes"]["0.0"][0]), rb["id"]
        t0 = time.perf_counter()
        model.set_image(image)
        sync(device)
        t_embed = time.perf_counter() - t0
        gt_t = torch.from_numpy(gt).to(device)
        rec = {k: rb[k] for k in ("id", "height", "width", "object_fraction", "gt_components", "gt_components_1pct")}
        rec["levels"] = {}
        pending = []
        for s in LEVELS:
            runs = []
            for box in rb["boxes"][str(s)]:
                masks, quality = model.predict(box, True)
                chosen = int(quality.argmax())
                top = masks[chosen]
                single, single_q = model.predict(box, False)
                single = single[0]
                x = {"box": box, "iou": L0.scores(top, gt_t, None), "quality": float(quality[chosen]),
                     "selected": chosen, "single_iou": L0.scores(single, gt_t, None),
                     "single_quality": float(single_q[0]), "single_equals_top": bool(torch.equal(single, top))}
                pending += [(x, "biou", pool.submit(L0.biou, gt_b, top.cpu().numpy())),
                            (x, "single_biou", pool.submit(L0.biou, gt_b, single.cpu().numpy()))]
                if s == 0:
                    ious = [L0.scores(masks[i], gt_t, None) for i in range(masks.shape[0])]
                    best = int(np.argmax(ious))
                    rec["best_of_3_iou"] = ious[best]  # ORACLE: picked with the ground truth
                    rec["candidate_ious"] = ious
                    rec["candidate_quality"] = [float(q) for q in quality]
                    pending.append((rec, "best_of_3_biou", pool.submit(L0.biou, gt_b, masks[best].cpu().numpy())))
                    if args.save_masks:
                        np.savez_compressed(args.save_masks / f"{rb['id']}.npz", top=np.packbits(top.cpu().numpy()),
                                            single=np.packbits(single.cpu().numpy()), shape=np.array(gt.shape))
                runs.append(x)
            rec["levels"][str(s)] = {"runs": runs}
        for d, k, f in pending:
            d[k] = f.result()
        for s in LEVELS:
            lv = rec["levels"][str(s)]
            for k in ("iou", "biou", "single_iou", "single_biou"):
                lv[k] = float(np.mean([x[k] for x in lv["runs"]]))
        rec["embed_seconds"], rec["seconds"] = t_embed, time.perf_counter() - t0
        records.append(rec)
        if device == "mps" and (idx + 1) % 25 == 0:
            torch.mps.empty_cache()
        if (idx + 1) % 25 == 0 or idx + 1 == len(images) or idx < 3:
            el = time.perf_counter() - start
            m = np.mean([r["levels"]["0.0"]["single_iou"] for r in records])
            t = np.mean([r["levels"]["0.0"]["iou"] for r in records])
            print(f"{args.domain}/{args.model} {idx + 1}/{len(images)} exact box: single {m:.4f} top {t:.4f} "
                  f"({el / (idx + 1):.2f} s/img, ETA {el / (idx + 1) * (len(images) - idx - 1) / 60:.1f} min)",
                  flush=True)
    pool.shutdown()
    loader.shutdown()
    wall = time.perf_counter() - start
    meta = {"domain": args.domain, "model_key": args.model, "model": model.name, "precision": "float32", **model.info,
            "checkpoint_sha256": ckpt_sha, "device": device, "torch": torch.__version__,
            "PYTORCH_ENABLE_MPS_FALLBACK": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
            "boxes_file": str(boxes_path(args.domain).relative_to(ROOT)), "n_images": len(records),
            "subset": {"limit": args.limit, "ids": args.ids} if (args.limit or args.ids) else None,
            "model_load_seconds": t_load, "wall_seconds": wall, "seconds_per_image": wall / len(records),
            "embed_seconds_mean": float(np.mean([r["embed_seconds"] for r in records]))}
    tag = f"-{args.tag}" if args.tag else ""
    args.out.mkdir(parents=True, exist_ok=True)
    out = (args.out / f"results-{args.model}-{args.domain}{tag}.json").resolve()
    out.write_text(json.dumps({**meta, "records": records}, indent=1) + "\n")
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"wrote {shown} ({wall / 60:.1f} min)", flush=True)


# --------------------------------------------------------------------------------------------- compare
def boot_ix(n, seed):
    return np.random.default_rng(seed).integers(0, n, (N_BOOT, n))


def paired(a, b, ix):
    d = a - b
    q = lambda v: np.quantile(v[ix].mean(1), [0.025, 0.975]).tolist()  # noqa: E731
    return {"n": int(len(a)), "a_mean": float(a.mean()), "a_ci95": q(a), "b_mean": float(b.mean()), "b_ci95": q(b),
            "diff_mean": float(d.mean()), "diff_ci95": q(d), "diff_median": float(np.median(d)),
            "share_a_better": float((d > 0).mean()), "share_b_better": float((d < 0).mean()),
            "a_share_below_0.90": float((a < 0.9).mean()), "b_share_below_0.90": float((b < 0.9).mean())}


FIELDS = {  # name -> per-record value
    "single_iou_exact": lambda r: r["levels"]["0.0"]["single_iou"],
    "top_iou_exact": lambda r: r["levels"]["0.0"]["iou"],
    "single_biou_exact": lambda r: r["levels"]["0.0"]["single_biou"],
    "top_biou_exact": lambda r: r["levels"]["0.0"]["biou"],
    "best_of_3_iou_exact_ORACLE": lambda r: r["best_of_3_iou"],
    **{f"single_iou_jitter_{s}": (lambda s: lambda r: r["levels"][str(s)]["single_iou"])(s) for s in LEVELS[1:]},
    **{f"top_iou_jitter_{s}": (lambda s: lambda r: r["levels"][str(s)]["iou"])(s) for s in LEVELS[1:]},
}


def compare(args):
    source = args.input or args.out
    report = {"rule": "PILOT-PLAN.md: lead = mean over pilot images of IoU(SAM 3 single, exact box) - IoU(L0 top, exact "
                      "box); significant if the paired 95% bootstrap interval lies above 0; choose the larger lead",
              "bootstrap": f"{N_BOOT} resamples of images, same resample for both models", "domains": {}}
    for k, domain in enumerate(DOMAINS):
        res = {}
        for m in MODELS:
            p = source / f"results-{m}-{domain}.json"
            if p.exists():
                res[m] = json.loads(p.read_text())
        if "sam3" not in res or "l0" not in res:
            print(f"{domain}: missing results ({sorted(res)}); skipped", flush=True)
            continue
        ids = [r["id"] for r in res["l0"]["records"]]
        for m, v in res.items():
            assert [r["id"] for r in v["records"]] == ids, f"{m}/{domain}: different images"
            assert v["n_images"] == 300 and v["subset"] is None, f"{m}/{domain}: not the full pilot"
            for r, q in zip(v["records"], res["l0"]["records"]):
                assert all(x["box"] == y["box"] for s in LEVELS for x, y in
                           zip(r["levels"][str(s)]["runs"], q["levels"][str(s)]["runs"])), f"{m}/{domain}: boxes differ"
        ix = boot_ix(len(ids), BOX_SEED + 10 + k)
        arr = lambda m, f: np.array([f(r) for r in res[m]["records"]], dtype=float)  # noqa: E731
        d = {"n_images": len(ids),
             "decision_lead": paired(arr("sam3", FIELDS["single_iou_exact"]), arr("l0", FIELDS["top_iou_exact"]), ix),
             "decision_lead_boundary_iou": paired(arr("sam3", FIELDS["single_biou_exact"]),
                                                  arr("l0", FIELDS["top_biou_exact"]), ix),
             "per_model": {m: {f: float(arr(m, fn).mean()) for f, fn in FIELDS.items()} for m in res},
             "pairs": {}}
        pairs = [("sam3", "l0"), ("sam21", "l0"), ("sam3", "sam21")]
        for a, b in pairs:
            if a in res and b in res:
                d["pairs"][f"{a}_vs_{b}"] = {f: paired(arr(a, fn), arr(b, fn), ix) for f, fn in FIELDS.items()}
        several = np.array([r["gt_components_1pct"] > 1 for r in res["l0"]["records"]])
        d["several_parts"] = {"rule": "8-connected ground-truth parts holding >= 1% of the mask > 1",
                              "n_images": int(several.sum())}
        for name, sel in (("one_part", ~several), ("several_parts", several)):
            if sel.sum() >= 2:
                sx = boot_ix(int(sel.sum()), BOX_SEED + 20 + k + (5 if name == "several_parts" else 0))
                d["several_parts"][name] = paired(arr("sam3", FIELDS["single_iou_exact"])[sel],
                                                  arr("l0", FIELDS["top_iou_exact"])[sel], sx)
        d["seconds_per_image"] = {m: v["seconds_per_image"] for m, v in res.items()}
        report["domains"][domain] = d
    leads = {k: v["decision_lead"] for k, v in report["domains"].items()}
    if len(leads) == 2:
        best = max(leads, key=lambda k: leads[k]["diff_mean"])
        report["choice"] = {"domain": best, "lead": leads[best]["diff_mean"],
                            "significant": {k: v["diff_ci95"][0] > 0 for k, v in leads.items()}}
    if not leads:
        raise SystemExit(f"No comparable pilot scores in {source}. Use --input results/pilot for recorded scores.")
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "pilot-summary.json"
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: {"lead": v["diff_mean"], "ci95": v["diff_ci95"]} for k, v in leads.items()}, indent=1))
    print(json.dumps(report.get("choice"), indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("boxes")
    b.add_argument("--domain", required=True, choices=list(DOMAINS))
    r = sub.add_parser("run")
    r.add_argument("--domain", required=True, choices=list(DOMAINS))
    r.add_argument("--model", required=True, choices=MODELS)
    r.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--ids", default="", help="comma-separated image ids (checks)")
    r.add_argument("--save-masks", type=Path, default=None, help="save exact-box top and single masks here")
    r.add_argument("--tag", default="", help="suffix for the results file name (checks)")
    r.add_argument("--out", type=Path, default=ROOT / "runs/pilot")
    c = sub.add_parser("compare")
    c.add_argument("--input", type=Path, help="read model scores here (defaults to --out)")
    c.add_argument("--out", type=Path, default=ROOT / "runs/pilot")
    args = ap.parse_args()
    {"boxes": lambda: make_boxes(args.domain), "run": lambda: run(args), "compare": lambda: compare(args)}[args.cmd]()


if __name__ == "__main__":
    main()
