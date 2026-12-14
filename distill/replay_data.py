"""Build the isolated general replay set and cache frozen released-L0 prompt targets."""

import argparse
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_util

import common as C
import data as D
from train import forward_batched
from retention import COCO, digest, write_json

DATA = C.ROOT / "data/coco/replay-train2017"
SOURCE = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"
PER_BAND = 128
SEED = 65942
LIMIT = 120 * 1024**2


def deepest_click(mask):
    distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 0)[1:-1, 1:-1]
    row, col = np.unravel_index(distance.argmax(), distance.shape)
    if distance[row, col] <= 0:
        raise ValueError("Selected instance has no positive pixel")
    return [int(col), int(row)]


def select_instances():
    data = json.loads((COCO / "annotations/instances_train2017.json").read_text())
    images = {row["id"]: row for row in data["images"]}
    val_ids = {row["id"] for row in json.loads((COCO / "annotations/instances_val2017.json").read_text())["images"]}
    assert not images.keys() & val_ids
    groups = {"small": [], "medium": [], "large": []}
    for ann in data["annotations"]:
        if ann["iscrowd"] or ann["area"] < 64 or not isinstance(ann["segmentation"], list):
            continue
        area = ann["area"]
        band = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
        groups[band].append(ann)
    rng = random.Random(SEED)
    seen, rows = set(), []
    for band, anns in groups.items():
        rng.shuffle(anns)
        count = 0
        for ann in anns:
            image_id = ann["image_id"]
            if image_id in seen:
                continue
            image = images[image_id]
            name, h, w = image["file_name"], image["height"], image["width"]
            assert re.fullmatch(r"[0-9]{12}\.jpg", name)
            if not (0 < h <= 4096 and 0 < w <= 4096):
                continue
            x, y, width, height = ann["bbox"]
            box = [max(0, x), max(0, y), min(w, x + width), min(h, y + height)]
            if not (box[2] > box[0] and box[3] > box[1]):
                continue
            rle = mask_util.merge(mask_util.frPyObjects(ann["segmentation"], h, w))
            mask = mask_util.decode(rle) > 0
            if not mask.any():
                continue
            point = deepest_click(mask)
            if not (box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]):
                continue
            rows.append({"id": image_id, "annotation_id": ann["id"], "category_id": ann["category_id"],
                         "file": name, "box": box, "point": point, "size": band, "hw": [h, w]})
            seen.add(image_id)
            count += 1
            if count == PER_BAND:
                break
        assert count == PER_BAND
    return rows


def download_one(row):
    path = DATA / "images" / row["file"]
    if not path.exists():
        temp = path.with_suffix(".part")
        for attempt in range(3):
            try:
                with urlopen(SOURCE + row["file"], timeout=25) as stream:
                    data = stream.read(2 * 1024**2 + 1)
                if not data or len(data) > 2 * 1024**2:
                    raise ValueError(f"Unexpected size of {row['file']}")
                temp.write_bytes(data)
                with Image.open(temp) as image:
                    assert image.format == "JPEG" and list(reversed(image.size)) == row["hw"]
                    image.verify()
                temp.replace(path)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
            finally:
                temp.unlink(missing_ok=True)
    return path.stat().st_size


def exclude_overlap(rows):
    sys.path.insert(0, str(C.ROOT / "analysis/test-overlap"))
    from find_overlap import AUTO, features

    paths = sorted((COCO / "val2017").glob("*.jpg"))
    assert len(paths) == 5000
    validations = len(paths)
    train_dir = C.ROOT / "data/cod10k/TrainDataset/Imgs"
    paths.extend(sorted(train_dir.glob("COD10K-CAM-*.jpg")))
    paths.extend(row[1] for dataset in ("cod10k-test", "nc4k") for row in C.set_items(dataset))
    replay_paths = [DATA / "images" / row["file"] for row in rows]
    with ThreadPoolExecutor(max_workers=4) as pool:
        replay = list(pool.map(features, replay_paths))
        audit = list(pool.map(features, paths))
    primary = np.stack([row[1] for row in replay])
    mirrored = np.stack([row[2] for row in replay])
    others = np.stack([row[1] for row in audit])
    score = np.maximum(primary @ others.T, mirrored @ others.T) / primary.shape[1]
    cross = np.maximum(primary @ primary.T, mirrored @ primary.T) / primary.shape[1]
    removed, chosen = [], []
    for index, row in enumerate(rows):
        best = int(score[index].argmax())
        duplicates = [j for j in chosen if cross[index, j] >= AUTO]
        if score[index, best] >= AUTO or duplicates:
            other = paths[best] if score[index, best] >= AUTO else replay_paths[duplicates[0]]
            removed.append({"id": row["id"], "matched_file": other.name})
        else:
            chosen.append(index)
    print(f"Audited {len(rows)} replay images against {len(paths)} images ({validations} COCO val); "
          f"excluded {len(removed)}", flush=True)
    return [rows[index] for index in chosen], removed, len(paths)


def prepare():
    cv2.setNumThreads(1)
    (DATA / "images").mkdir(parents=True, exist_ok=True)
    choice = DATA / "selected.json"
    if not choice.exists():
        write_json(choice, select_instances())
    rows = json.loads(choice.read_text())
    assert len(rows) == PER_BAND * 3 and len({row["id"] for row in rows}) == len(rows)
    with ThreadPoolExecutor(max_workers=8) as pool:
        size = sum(pool.map(download_one, rows))
    if size > LIMIT:
        raise ValueError(f"COCO subset exceeds the {LIMIT} byte bound")
    print(f"Verified {len(rows)} COCO train JPEGs, {size:,} bytes", flush=True)
    keep, removed, n_audited = exclude_overlap(rows)
    for row in keep:
        row["sha256"] = digest(DATA / "images" / row["file"])
    write_json(DATA / "manifest.json", {"source": SOURCE, "seed": SEED, "download_bytes": size,
                                       "audit_count": n_audited, "excluded": removed, "images": keep})


def scaled_prompt(box, click, hw):
    h, w = hw
    ph, pw = D.preprocess_shape(h, w, 1024)
    factors = np.asarray([pw / w, ph / h])
    return ((np.asarray(box).reshape(2, 2) * factors).reshape(4),
            (np.asarray(click) + .5) * factors - .5)


def normalized_image(image, device):
    img = image.to(device).permute(2, 0, 1).float()
    h, w = img.shape[-2:]
    return F.pad((img - D.MEAN.to(device)) / D.STD.to(device), (0, 512 - w, 0, 512 - h))


def prompts(entries, device):
    boxes = torch.tensor(np.stack([row["box"] for row in entries]), dtype=torch.float32, device=device)
    coordinates = torch.tensor(np.stack([row["point"] for row in entries]), dtype=torch.float32, device=device)[:, None]
    clicks = (coordinates, torch.ones(coordinates.shape[:2], dtype=torch.long, device=device))
    return boxes, clicks


def selected(masks, scores):
    ix = torch.arange(len(scores), device=scores.device)
    pick = scores.detach().argmax(dim=1)
    return masks[ix, pick], scores[ix, pick]


def target_entries():
    from efficientvit.models.efficientvit.sam import SamResize

    manifest = json.loads((DATA / "manifest.json").read_text())
    resize = SamResize(512)
    general = []
    for row in manifest["images"]:
        path = DATA / "images" / row["file"]
        assert digest(path) == row["sha256"]
        with Image.open(path) as image:
            resized = resize(np.asarray(image.convert("RGB")))
        box, click = scaled_prompt(row["box"], row["point"], row["hw"])
        general.append({"id": row["id"], "image": torch.from_numpy(resized.copy()), "box": box.tolist(), "point": click.tolist()})
    if len(general) != 384:
        raise ValueError("Expected 384 COCO training examples")
    return general


def cache_teacher(target):
    """Save frozen L0 outputs for this study before either arm updates any weights."""
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model = C.load_l0()
    entries = target_entries()
    with torch.inference_mode():
        for start in range(0, len(entries), 8):
            batch = entries[start:start + 8]
            images = torch.stack([normalized_image(row["image"], "cuda") for row in batch])
            boxes, clicks = prompts(batch, "cuda")
            embedding = model.image_encoder(images)
            for name, box, point in (("box", boxes, None), ("click", None, clicks)):
                masks, predicted_iou = forward_batched(model, images, box, True,
                                                        points=point, embedding=embedding)
                logits, quality = selected(masks, predicted_iou)
                assert torch.isfinite(logits).all() and torch.isfinite(quality).all()
                for row, mask, iou in zip(batch, logits.cpu(), quality.cpu(), strict=True):
                    row[f"{name}_logits"] = mask.to(torch.float16)
                    row[f"{name}_iou"] = float(iou)
    torch.save({"general": entries, "released_sha256": digest(C.L0_CKPT),
                "manifest_sha256": digest(DATA / "manifest.json")}, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare"])
    parser.parse_args()
    prepare()
