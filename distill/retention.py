"""Score the box-corner pilot or a fixed encoder/decoder weight average."""
import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from PIL import Image

import common as C
from box_inference import BoxModel
from train import PILOT_OVERLAP

COCO = C.ROOT / "data/coco"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(data) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def calibration_ids(images):
    # Retain the 120 images used for qualitative inspection in the development set.
    inspected = set(random.Random(65940).sample(sorted(images), 120))
    extra = random.Random(65941).sample(sorted(images.keys() - inspected), 280)
    return inspected.union(extra)


def averaged_state(released, trained):
    """Use the reported mix, including encoder BatchNorm statistics."""
    if released.keys() != trained.keys():
        raise ValueError("Expected an L0 state dictionary")
    result = {}
    for key, base in released.items():
        tuned = trained[key]
        if tuned.shape != base.shape or tuned.dtype != base.dtype:
            raise ValueError(f"Incompatible tensor: {key}")
        share = .55 if key.startswith("image_encoder.") else .40
        result[key] = torch.lerp(base, tuned, share) if base.is_floating_point() else base
    return result


def mask_iou(pred, target):
    union = np.count_nonzero(pred | target)
    return np.count_nonzero(pred & target) / union if union else 1.0


def pilot_score(records):
    scores = {k: v for k, v in records if k != PILOT_OVERLAP}
    if len(scores) != 299:
        raise ValueError("Incomplete pilot results")
    return 100 * float(np.mean(list(scores.values())))


def prefetch(items, load):
    """Decode in order while overlapping the next few pool reads."""
    workers = min(4, len(items))
    if not workers:
        return
    with ThreadPoolExecutor(workers) as loader:
        futures = [loader.submit(load, item) for item in items[:workers]]
        for index, item in enumerate(items):
            slot = index % workers
            loaded = futures[slot].result()
            if index + workers < len(items):
                futures[slot] = loader.submit(load, items[index + workers])
            yield item, loaded


def camo_scores(model, dataset):
    boxes = C.load_boxes(dataset)
    items = C.set_items(dataset)
    records = []
    def load(item):
        return C.L0H.load("cod10k", item[1], item[2])[:2]

    for index, (item, (rgb, gt)) in enumerate(prefetch(items, load), 1):
        image_id = item[0]
        box = boxes[image_id]["0.0"][0]
        model.set_image(rgb)
        records.append([image_id, mask_iou(model.predict(box), gt)])
        if index % 500 == 0 or index == len(items):
            print(f"{dataset}: {index}/{len(items)}", flush=True)
    return records


def coco_scores(model, phase):
    from eval_sam_model import ann_to_mask, bbox_xywh_to_xyxy, predict_mask_from_box, predict_mask_from_point
    from sam_eval_utils import Clicker, iou

    manifest = json.loads((COCO / "annotations/instances_val2017.json").read_text())
    images = {row["id"]: row["file_name"] for row in manifest["images"]}
    assert len(images) == 5000
    calibration = calibration_ids(images)
    ids = sorted(calibration if phase == "calibrate" else images.keys() - calibration)
    annotations = defaultdict(list)
    for ann in manifest["annotations"]:
        if ann["area"] >= 1:
            annotations[ann["image_id"]].append(ann)

    out = []
    def load(image_id):
        with Image.open(COCO / "val2017" / images[image_id]) as photo:
            return np.asarray(photo.convert("RGB"))

    start = time.perf_counter()
    for index, (image_id, rgb) in enumerate(prefetch(ids, load), 1):
        if annotations[image_id]:
            model.set_image(rgb)
        box_sum = click_sum = 0.
        for ann in annotations[image_id]:
            gt = ann_to_mask(ann, *rgb.shape[:2])
            box = np.asarray(bbox_xywh_to_xyxy(ann["bbox"]))
            box_sum += iou(predict_mask_from_box(model.predictor, box), gt)
            clicker = Clicker(gt_mask=gt)
            clicker.make_next_click(np.zeros_like(gt))
            click = clicker.clicks_list[-1]
            coords = np.asarray([click.coords[::-1]])
            labels = np.asarray([int(click.is_positive)])
            click_sum += iou(predict_mask_from_point(model.predictor, coords, labels), gt)
        out.append([image_id, len(annotations[image_id]), box_sum, click_sum])
        if index % 250 == 0 or index == len(ids):
            elapsed = time.perf_counter() - start
            print(f"COCO: {index}/{len(ids)} ({elapsed / index:.3f} s/image)", flush=True)
    return out, sorted(calibration)


def coco_mean(records):
    count = sum(row[1] for row in records)
    return {
        "images": len(records), "instances": count,
        "box": sum(row[2] for row in records) / count,
        "one_click": sum(row[3] for row in records) / count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="trained state_dict.pt, omit for the released reference")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model = BoxModel(device="cpu")
    if args.weights:
        trained = torch.load(args.weights, map_location="cpu", weights_only=True)
        model.model.load_state_dict(averaged_state(model.model.state_dict(), trained))
    model.model.cuda()
    model.device = "cuda"
    summary = {"weights_sha256": digest(args.weights) if args.weights else None}
    for dataset, count in (("cod10k-test", 2026), ("nc4k", 4121)):
        scores = camo_scores(model, dataset)
        if len(scores) != count:
            raise ValueError(f"Incomplete {dataset}")
        summary[dataset] = 100 * float(np.mean([x[1] for x in scores]))
    records, _ = coco_scores(model, "heldout")
    summary["coco4600"] = coco_mean(records)
    if len(records) != 4600 or summary["coco4600"]["instances"] != 33703:
        raise ValueError("Unexpected COCO holdout")
    write_json(args.out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
