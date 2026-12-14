"""Training data for L0: every COD10K training image once, already in L0's 512 frame (cached in data/cache/).

Per image (all from the frozen split; the pilot images are cached too, for evaluation only):
  image      uint8 [h, w, 3], resized with EfficientViT-SAM's own inference resize (SamResize(512), PIL bilinear),
             so training sees exactly what inference sees; normalized and padded to 512x512 on the GPU.
  human      uint8 [h, w], the human mask resized like the released trainer (bilinear with antialiasing, so edges
             are soft), times 255.
  sam3       uint8 [h, w], SAM 3's binary label (distill/make_teacher_labels.py) resized the same way.
  sam3_low   float16 [288, 288], SAM 3's logits before upsampling (soft-label ablation).
  box        float32 [4], the exact box (tight box of the whole human mask) in original pixels; hw, the original size.
(h, w) = EfficientViT-SAM's preprocess shape for a 512 long side.
The Human-500 + self control uses masks from an independently trained Human-500 checkpoint.
"""
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import common as C
from common import L0H

CACHE = C.ROOT / "data/cache/cod10k-train-512.pt"
TEACHER = C.ROOT / "data/teacher/sam3-cod10k"
MEAN = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
STD = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)


def resize_mask(mask_bool, hw):
    t = torch.from_numpy(mask_bool.astype(np.float32))[None, None]
    return (F.interpolate(t, hw, mode="bilinear", align_corners=False, antialias=True)[0, 0] * 255).round().to(torch.uint8)


def build_cache(path=CACHE):
    from efficientvit.models.efficientvit.sam import SamResize
    split = json.loads(C.SPLIT.read_text())
    teacher = {json.loads(l)["id"]: json.loads(l) for l in (TEACHER / "records.jsonl").read_text().splitlines()}
    resize = SamResize(512)
    items, t0 = {}, time.time()
    ids = [(i, p) for p in ("pilot", "human", "box_only") for i in split[p]]
    for k, (i, part) in enumerate(ids):
        image, gt, _, box = L0H.load("cod10k", C.ROOT / split["image_dir"] / f"{i}.jpg", C.ROOT / split["gt_dir"] / f"{i}.png")
        small = resize(image)  # Match EfficientViT-SAM inference resizing.
        hw = small.shape[:2]
        sam3 = np.asarray(Image.open(TEACHER / "masks" / f"{i}.png")) > 127
        z = np.load(TEACHER / "logits" / f"{i}.npz")
        assert sam3.shape == gt.shape and np.allclose(z["box"], box), i
        assert teacher[i]["part"] == part
        items[i] = {"part": part, "image": torch.from_numpy(small.copy()), "hw": tuple(gt.shape),
                    "box": torch.tensor(box, dtype=torch.float32), "human": resize_mask(gt, hw), "sam3": resize_mask(sam3, hw),
                    "sam3_low": torch.from_numpy(z["lowres"]).to(torch.float16)}
        if (k + 1) % 500 == 0:
            print(f"cache {k + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"items": items, "teacher_run": json.loads((TEACHER / "run.json").read_text())}, path)
    print(f"wrote {path} ({path.stat().st_size / 1e9:.2f} GB, {len(items)} images)")


def load_cache(path=CACHE):
    if not path.exists():
        build_cache(path)
    return torch.load(path, weights_only=False)["items"]


def preprocess_shape(h, w, long_side):
    s = long_side / max(h, w)
    return int(h * s + 0.5), int(w * s + 0.5)


def make_batch(items, ids, targets, rng, jitter=0.10, jitter_share=0.5, flip_share=0.5, device="cuda"):
    """Build a batch using the mask source specified for each image in targets.

    Return normalized images [B,3,512,512], target masks, teacher logits,
    box prompts [B,4] in the 1024-pixel frame, and a valid-pixel mask.
    Masks and logits have shape [B,1,512,512]. Teacher logits are zero
    for samples using another mask source.
    """
    imgs, tgts, lows, boxes, valid = [], [], [], [], []
    for i, src in zip(ids, targets):
        it = items[i]
        H, W = it["hw"]
        img = it["image"].to(device).permute(2, 0, 1).float()
        h, w = img.shape[-2:]
        tgt = it[src].to(device).float()[None] / 255
        low = it["sam3_low"].to(device).float()[None, None] if src == "sam3" else None
        box = it["box"].clone().numpy().astype(np.float64)
        if rng.random() < flip_share:
            img, tgt = img.flip(-1), tgt.flip(-1)
            low = low.flip(-1) if low is not None else None
            box = np.array([W - box[2], box[1], W - box[0], box[3]])
        if rng.random() < jitter_share:
            bw, bh = box[2] - box[0], box[3] - box[1]
            box = L0H.clip_box(box + rng.uniform(-jitter, jitter, 4) * np.array([bw, bh, bw, bh]), W, H)
        nh, nw = preprocess_shape(H, W, 1024)  # the prompt frame, as EfficientViTSamPredictor.apply_boxes
        boxes.append(torch.tensor(box * np.array([nw / W, nh / H, nw / W, nh / H]), dtype=torch.float32))
        img = F.pad((img - MEAN.to(device)) / STD.to(device), (0, 512 - w, 0, 512 - h))
        imgs.append(img)
        tgts.append(F.pad(tgt, (0, 512 - w, 0, 512 - h)))
        v = torch.zeros(1, 512, 512, device=device)
        v[:, :h, :w] = 1
        valid.append(v)
        if low is not None:
            lowr = F.interpolate(low, (h, w), mode="bilinear", align_corners=False)[0]
            lows.append(F.pad(lowr, (0, 512 - w, 0, 512 - h), value=-20.0))
        else:  # Keep unused logits finite for masked loss calculations.
            lows.append(torch.zeros((1, 512, 512), device=device))
    return (torch.stack(imgs), torch.stack(tgts), torch.stack(lows), torch.stack(boxes).to(device), torch.stack(valid))
