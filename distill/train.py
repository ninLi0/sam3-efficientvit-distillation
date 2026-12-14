"""Train a box-prompted EfficientViT-SAM-L0 student or generate L0 self-labels.

See distill/README.md for the training conditions and the full comparison.
"""
import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import data as D  # noqa: E402
from boundary_pairs import BoundaryPairs  # noqa: E402

# This pilot photo also occurs in training under another ID.
PILOT_OVERLAP = "COD10K-CAM-3-Flying-57-Dragonfly-3572"

RUNS = {
    "human500": {"human": "human", "box_only": None},
    "human500+sam3": {"human": "human", "box_only": "sam3"},
    "human500+self": {"human": "human", "box_only": "self"},
    "sam3only": {"human": "sam3", "box_only": "sam3"},
    "humanall": {"human": "human", "box_only": "human"},
    "abl-2pct": {"human": "human", "box_only": "sam3", "trainable": "2pct"},
    "pairs": {"human": "human", "box_only": "sam3", "soft": True},
    "mixed": {"human": "human", "box_only": "sam3", "soft": True},
    "abl-soft": {"human": "human", "box_only": "sam3", "soft": True},
}
TWO_PCT = ("mask_decoder.iou_token", "mask_decoder.mask_tokens", "mask_decoder.output_hypernetworks_mlps",
           "mask_decoder.iou_prediction_head")


# Point sampling follows EfficientViT-SAM's samcore/trainer/utils.py (bd2f026).
def point_sample(x, coords):
    return F.grid_sample(x, 2.0 * coords.unsqueeze(2) - 1.0, align_corners=False).squeeze(3)


def uncertain_points(logits, n=112 * 112, oversample=3.0, importance=0.75):
    b = logits.shape[0]
    m = int(n * oversample)
    coords = torch.rand(b, m, 2, device=logits.device)
    unc = -point_sample(logits, coords).abs()
    k = int(importance * n)
    idx = torch.topk(unc[:, 0], k=k, dim=1)[1] + m * torch.arange(b, device=logits.device)[:, None]
    coords = coords.view(-1, 2)[idx.view(-1)].view(b, k, 2)
    return torch.cat([coords, torch.rand(b, n - k, 2, device=logits.device)], 1)


def mask_losses(logits, target, teacher, soft, tau, *, mixed=False):
    """Compute the pixel and Dice losses. Only teacher examples may receive KL."""
    with torch.no_grad():
        coords = uncertain_points(logits)
        t = point_sample(target, coords).squeeze(1)
        zt = torch.nan_to_num(point_sample(teacher, coords).squeeze(1))
    z = point_sample(logits, coords).squeeze(1)
    first = F.binary_cross_entropy_with_logits(z, t, reduction="none").mean(1)
    if soft.any():
        pt = torch.sigmoid(zt / tau).clamp(1e-6, 1 - 1e-6)
        kl = pt * (pt.log() - F.logsigmoid(z / tau)) + (1 - pt) * ((1 - pt).log() - F.logsigmoid(-z / tau))
        kd = tau ** 2 * kl.mean(1)
        first = torch.where(soft, first + 0.25 * kd if mixed else kd, first)
    p = torch.sigmoid(z)
    dice = 1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)
    return first, dice


def forward_batched(model, imgs, boxes, multimask, *, points=None, embedding=None):
    """Decode one prompt per image without duplicating each image embedding."""
    emb = model.image_encoder(imgs) if embedding is None else embedding
    sparse, dense = model.prompt_encoder(points=points, boxes=boxes, masks=None)
    dec = model.mask_decoder
    tokens = torch.cat([dec.iou_token.weight, dec.mask_tokens.weight], dim=0).unsqueeze(0).expand(len(imgs), -1, -1)
    tokens = torch.cat((tokens, sparse), dim=1)
    src = emb + dense
    pos = model.prompt_encoder.get_dense_pe().expand(len(imgs), -1, -1, -1)
    b, c, h, w = src.shape
    hs, src = dec.transformer(src, pos, tokens)
    iou_out, mask_out = hs[:, 0, :], hs[:, 1:(1 + dec.num_mask_tokens), :]
    up = dec.output_upscaling(src.transpose(1, 2).view(b, c, h, w))
    hyper = torch.stack([dec.output_hypernetworks_mlps[i](mask_out[:, i, :]) for i in range(dec.num_mask_tokens)], dim=1)
    b, c, h, w = up.shape
    masks = (hyper @ up.view(b, c, h * w)).view(b, -1, h, w)
    iou = dec.iou_prediction_head(iou_out)
    sl = slice(1, None) if multimask else slice(0, 1)
    return masks[:, sl], iou[:, sl]


def step_loss(model, imgs, tgts, lows, boxes, valid, soft, multimask, tau, *, mixed=False, pairs=None):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=imgs.is_cuda):
        out, iou_pred = forward_batched(model, imgs, boxes, multimask)
    out, iou_pred = out.float(), iou_pred.float()
    losses, actual = [], []
    for c in range(out.shape[1]):
        up = F.interpolate(out[:, c:c + 1], (512, 512), mode="bilinear", align_corners=False)
        first, dice = mask_losses(up, tgts, lows, soft, tau, mixed=mixed)
        losses.append(20 * first + dice)
        with torch.no_grad():
            pm, tm = (up > 0) & (valid > 0), (tgts > 0.5) & (valid > 0)
            inter, union = (pm & tm).flatten(1).sum(1).float(), (pm | tm).flatten(1).sum(1).float()
            actual.append(torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union)))
    losses, actual = torch.stack(losses, 1), torch.stack(actual, 1)
    best = losses.min(1)
    mask_loss = best.values.mean()
    iou_loss = F.mse_loss(iou_pred, actual)
    paired = out.new_zeros(())
    if pairs is not None and soft.any():
        chosen = out[soft, best.indices[soft]].unsqueeze(1)
        selected = F.interpolate(chosen, (512, 512), mode="bilinear", align_corners=False)
        paired = pairs.loss(selected, lows[soft], valid[soft] > 0, tau)
    return mask_loss + iou_loss + paired, {
        "mask": mask_loss.item(), "iou": iou_loss.item(), "pairs": paired.item()
    }


def build_optimizer(model, args):
    enc, rest = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        group = enc if n.startswith("image_encoder.") else rest
        group.append((n, p))
    groups = []
    for params, lr in ((enc, args.enc_lr), (rest, args.lr)):
        wd = [p for n, p in params if not ("norm" in n or "bias" in n)]
        nwd = [p for n, p in params if "norm" in n or "bias" in n]
        groups += [{"params": wd, "lr": lr, "weight_decay": 0.1, "base_lr": lr},
                   {"params": nwd, "lr": lr, "weight_decay": 0.0, "base_lr": lr}]
    groups = [g for g in groups if g["params"]]
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, fused=True)


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def allocation(draw="original"):
    """Reassign the 500 human masks in memory, leaving the pilot and split file fixed."""
    split = json.loads(C.SPLIT.read_text())
    ids = sorted(split["human"] + split["box_only"])
    if (len(split["human"]), len(split["box_only"]), len(set(ids))) != (500, 2238, 2738):
        raise ValueError("Unexpected COD10K mask allocation")
    if set(ids).intersection(split["pilot"]) or len(set(split["pilot"])) != 300:
        raise ValueError("Invalid pilot IDs")
    if draw != "original":
        rng = np.random.default_rng({"A": 20261213, "B": 20261214}[draw])
        # Keep the two IDs of one training photo in the same group.
        twins = {i for i in ids if i.endswith(("-2875", "-2880"))}
        if len(twins) != 2:
            raise ValueError("Unexpected duplicate group")
        while True:
            chosen = {ids[k] for k in rng.permutation(len(ids))[:500]}
            if len(chosen & twins) != 1:
                break
        split.update(human=sorted(chosen), box_only=sorted(set(ids) - chosen))
    return split


def training_pool(cfg, split):
    pool = [(i, cfg["human"]) for i in split["human"]]
    if cfg["box_only"]:
        pool.extend((i, cfg["box_only"]) for i in split["box_only"])
    return pool


def load_self_labels(path, split):
    package = torch.load(path, map_location="cpu", weights_only=True)
    labels = package["labels"]
    if set(labels) != set(split["box_only"]):
        raise ValueError("Self-label IDs do not match this allocation")
    return labels


def make_self_labels(args, split, out):
    """Label the 2,238 extra images with a separate seed-100 Human-500 model."""
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor

    cfg = json.loads(args.weights.with_name("config.json").read_text())
    if (cfg["run"], cfg["seed"], cfg.get("draw", "original")) != ("human500", 100, args.draw):
        raise ValueError("Use Human-500 seed 100 trained with the same mask allocation")
    items = D.load_cache()
    model = C.load_l0(args.weights)
    pred = EfficientViTSamPredictor(model)
    labels, ious = {}, []
    with torch.inference_mode():
        for i in split["box_only"]:
            image, gt, _, box = C.L0H.load("cod10k", C.ROOT / split["image_dir"] / f"{i}.jpg", C.ROOT / split["gt_dir"] / f"{i}.png")
            assert np.allclose(box, items[i]["box"].numpy())
            pred.set_image(image)
            bt = torch.as_tensor(pred.apply_boxes(np.asarray(box, dtype=float)[None]), dtype=torch.float, device="cuda")
            m, _, _ = pred.predict_torch(None, None, bt, None, False)
            lab = m[0, 0].cpu().numpy()
            labels[i] = D.resize_mask(lab, tuple(items[i]["image"].shape[:2]))
            ious.append(C.L0H.scores(torch.from_numpy(lab), torch.from_numpy(gt), None))
    summary = {"weights": str(args.weights), "draw": args.draw, "n": len(labels),
               "mean_iou_vs_human": float(np.mean(ious))}
    torch.save({"labels": labels, **summary}, out / "self.pt")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", choices=list(RUNS))
    mode.add_argument("--make-self-labels", action="store_true")
    ap.add_argument("--draw", choices=["original", "A", "B"], default="original")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4, help="prompt encoder and mask decoder")
    ap.add_argument("--enc-lr", type=float, default=3e-5, help="image encoder")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--tau", type=float, default=2.0, help="temperature for teacher probabilities")
    ap.add_argument("--self-labels", type=Path, help="self.pt for human500+self")
    ap.add_argument("--weights", type=Path, help="Human-500 seed-100 model.pt for label generation")
    ap.add_argument("--out", type=Path, help="new output directory under runs/ by default")
    ap.add_argument("--no-eval", action="store_true", help="skip the final pilot check")
    args = ap.parse_args()
    if args.make_self_labels != bool(args.weights):
        ap.error("--make-self-labels and --weights must be used together")
    if (args.run == "human500+self") != bool(args.self_labels):
        ap.error("only human500+self requires --self-labels")
    if args.steps <= 0 or args.batch <= 0 or args.warmup < 0 or args.seed < 0:
        ap.error("steps and batch must be positive, warmup and seed nonnegative")
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.enc_lr, args.tau)):
        ap.error("learning rates and temperature must be finite and positive")
    return args


def main():
    args = parse_args()
    split = allocation(args.draw)
    tag = "self-labels" if args.make_self_labels else f"{args.run}-s{args.seed}"
    out = args.out or C.ROOT / "runs" / tag
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Training requires a CUDA GPU with bfloat16 support.")
    if not D.CACHE.is_file():
        raise SystemExit("Build the training cache first with orcd/check.sbatch.")
    out.mkdir(parents=True, exist_ok=False)
    if args.make_self_labels:
        return make_self_labels(args, split, out)

    cfg = RUNS[args.run]
    pool = training_pool(cfg, split)
    if args.batch > len(pool):
        raise ValueError("Batch exceeds the training pool")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    items = D.load_cache()
    if args.self_labels:
        for i, mask in load_self_labels(args.self_labels, split).items():
            if mask.shape != items[i]["human"].shape:
                raise ValueError(f"Self-label shape mismatch for {i}")
            items[i]["self"] = mask

    model = C.load_l0()
    pairs = BoundaryPairs(args.seed + 125983) if args.run == "pairs" else None
    if cfg.get("trainable") == "2pct":
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith(TWO_PCT)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = build_optimizer(model, args)
    revision = subprocess.run(["git", "-C", str(C.ROOT), "rev-parse", "HEAD"],
                              text=True, capture_output=True).stdout.strip()
    config = {**vars(args), **cfg, "out": str(out), "self_labels": str(args.self_labels) if args.self_labels else None,
              "pool_size": len(pool), "pool_sources": {s: sum(x == s for _, x in pool) for s in sorted({x for _, x in pool})},
              "trainable_params": n_train, "total_params": sum(p.numel() for p in model.parameters()),
              "git_head": revision or None, "torch": str(torch.__version__), "device": torch.cuda.get_device_name(0)}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"{args.run} seed {args.seed}, {len(pool)} images, {config['pool_sources']}, {n_train:,} trainable")

    model.train(cfg.get("trainable") != "2pct")
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    order, pos = [], 0
    interval = []
    with (out / "log.jsonl").open("x") as log:
        for step in range(args.steps):
            if pos + args.batch > len(order):
                order, pos = list(rng.permutation(len(pool))), 0
            batch = [pool[j] for j in order[pos:pos + args.batch]]
            pos += args.batch
            ids, sources = zip(*batch)
            tensors = D.make_batch(items, ids, sources, rng)
            soft = torch.tensor([bool(cfg.get("soft")) and s == "sam3" for s in sources], device="cuda")
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * lr_factor(step, args.steps, args.warmup)
            loss, parts = step_loss(model, *tensors, soft, bool(rng.random() < 0.5), args.tau,
                                    mixed=args.run == "mixed", pairs=pairs)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                  2.0, error_if_nonfinite=True)
            opt.step()
            interval.append({"loss": loss.item(), **parts})
            if (step + 1) % 25 == 0 or step + 1 == args.steps:
                means = {k: sum(row[k] for row in interval) / len(interval) for k in interval[0]}
                rec = {"step": step + 1, **means, "grad_norm": float(norm),
                       "lr": opt.param_groups[-1]["lr"], "seconds": time.monotonic() - start}
                print(json.dumps(rec, allow_nan=False), file=log, flush=True)
                print(f"Step {step + 1}/{args.steps} loss {means['loss']:.4f}", flush=True)
                interval.clear()
    model.eval()
    seconds = time.monotonic() - start
    summary = {"train_seconds": seconds, "seconds_per_step": seconds / args.steps,
               "peak_gpu_memory_GiB": torch.cuda.max_memory_allocated() / 2**30, "trainable_params": n_train}
    torch.save({"model": model.state_dict(), "config": config}, out / "model.pt")
    torch.save(model.state_dict(), out / "state_dict.pt")
    if not args.no_eval:
        import evaluate as E
        recs, _ = E.evaluate(model, "pilot", check_cpu=0, log_every=300)
        kept = set(split["pilot"]) - {PILOT_OVERLAP}
        summary["pilot"] = E.summarize(recs, keep=kept)
        if summary["pilot"]["n_images"] != 299:
            raise ValueError("Expected 299 nonoverlapping pilot images")
        print("Pilot mean IoU", summary["pilot"]["iou"]["exact"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
