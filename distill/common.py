"""Shared pieces of the distillation pipeline: paths, test sets and their boxes, L0 loading, GPU metrics."""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/efficientvit"))
sys.path.insert(0, str(ROOT / "analysis/headroom"))
import eval_l0_headroom as L0H  # noqa: E402

L0_CKPT = ROOT / "data/checkpoints/efficientvit_sam_l0.pt"
SPLIT = ROOT / "splits/cod10k-train-split.json"
BOXES = ROOT / "distill/boxes"
LEVELS = ["0.0", "0.05", "0.1", "0.2"]
N_JITTER, BOX_SEED = 5, 20261120  # the pilot's box rule (analysis/pilot/eval_pilot.py)

# name: (image dir, mask dir, image glob, boxes file)
SETS = {
    "pilot": ("data/cod10k/TrainDataset/Imgs", "data/cod10k/TrainDataset/GT", None, ROOT / "analysis/pilot/boxes-cod10k.json"),
    "cod10k-test": ("data/cod10k/TestDataset/Imgs", "data/cod10k/TestDataset/GT", "COD10K-CAM-*.jpg", BOXES / "boxes-cod10k-test.json"),
    "nc4k": ("data/nc4k/NC4K/Imgs", "data/nc4k/NC4K/GT", "*.jpg", BOXES / "boxes-nc4k.json"),
}
DEDUP = {"cod10k-test": ROOT / "analysis/test-overlap/overlap-cod10k-test.json",
         "nc4k": ROOT / "analysis/test-overlap/overlap-nc4k.json"}


def set_items(name):
    """[(id, image path, mask path)] of a test set, sorted by id (the pilot: the 300 pilot images)."""
    im_dir, gt_dir, pattern, _ = SETS[name]
    if name == "pilot":
        ids = json.loads(SPLIT.read_text())["pilot"]
    else:
        ids = sorted(p.stem for p in (ROOT / im_dir).glob(pattern))
    return [(i, ROOT / im_dir / f"{i}.jpg", ROOT / gt_dir / f"{i}.png") for i in ids]


def dedup_ids(name):
    if name not in DEDUP:
        return None
    return set(json.loads(DEDUP[name].read_text())["excluded_from_deduplicated_set"])


def draw_boxes(name, image_id, gt):
    """The pilot's rule: the exact box (tight box of the whole mask), then for s in 0.05/0.1/0.2 five boxes whose four
    coordinates move by uniform(-s, s) times the exact box's width/height, clipped; generator per image id."""
    h, w = gt.shape
    ref = L0H.bbox(gt)
    rng = np.random.default_rng([BOX_SEED, zlib.crc32(image_id.encode())])
    bw, bh = ref[2] - ref[0], ref[3] - ref[1]
    out = {"0.0": [ref.tolist()]}
    for s in LEVELS[1:]:
        out[s] = [L0H.clip_box(ref + rng.uniform(-float(s), float(s), 4) * np.array([bw, bh, bw, bh]), w, h).tolist()
                  for _ in range(N_JITTER)]
    return out


def load_boxes(name):
    d = json.loads(SETS[name][3].read_text())
    return {r["id"]: r["boxes"] for r in d["images"]}


CKPTS = {"l0": L0_CKPT, "l1": ROOT / "data/checkpoints/efficientvit_sam_l1.pt",
         "l2": ROOT / "data/checkpoints/efficientvit_sam_l2.pt"}


def load_l0(weights=None, device="cuda", name="l0"):
    """The released EfficientViT-SAM-L0 (or L1/L2 for comparison), optionally with fine-tuned weights."""
    from efficientvit.sam_model_zoo import create_sam_model
    model = create_sam_model(name, pretrained=True, weight_url=str(CKPTS[name]))
    if weights:
        # Allow checkpoint metadata types required by weights-only loading.
        import pathlib
        from torch.torch_version import TorchVersion
        with torch.serialization.safe_globals([TorchVersion, pathlib.PosixPath]):
            state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"] if "model" in state else state)
    return model.to(device).eval()


def boundary_gpu(mask, ratio=0.02):
    """Same band as eval_l0_headroom.boundary (Cheng et al. 2021), on the GPU: the mask minus its erosion by a
    (2d+1) square, d = ratio * image diagonal, with the outside of the image counting as background.
    mask: [N, H, W] bool -> [N, H, W] bool."""
    h, w = mask.shape[-2:]
    d = max(1, int(round(ratio * float(np.sqrt(h * h + w * w)))))
    inv = F.pad((~mask).to(torch.float16)[:, None], (d, d, d, d), value=1.0)
    near_bg = F.max_pool2d(F.max_pool2d(inv, (1, 2 * d + 1), stride=1), (2 * d + 1, 1), stride=1)[:, 0] > 0
    return mask & near_bg


def iou_gpu(pred, gt):
    """pred [N, H, W] bool, gt [H, W] bool -> [N] float (1.0 when both are empty)."""
    inter = (pred & gt).flatten(1).sum(1).float()
    union = (pred | gt).flatten(1).sum(1).float()
    return torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))
