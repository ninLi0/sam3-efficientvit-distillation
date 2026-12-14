"""Prepare the live demo's selected images from local benchmark datasets."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "distill"))
import common as C  # noqa: E402


def camouflage(data_root, case):
    image_dir, mask_dir, _, _ = C.SETS[case["dataset"]]
    identifier = case["image_id"]
    photo = data_root / Path(image_dir).relative_to("data") / f"{identifier}.jpg"
    mask = data_root / Path(mask_dir).relative_to("data") / f"{identifier}.png"
    if not photo.is_file() or not mask.is_file():
        return None
    rgb, target, _, _ = C.L0H.load("cod10k", photo, mask)
    return rgb, target


def coco_example(data_root, coco, case):
    if coco is None:
        return None
    ann = coco.anns[case["annotation_id"]]
    if ann["image_id"] != case["image_id"]:
        raise ValueError(f"COCO image and annotation do not match for {case['key']}")
    filename = coco.imgs[ann["image_id"]]["file_name"]
    path = data_root / "coco" / "val2017" / filename
    if not path.is_file():
        return None
    with Image.open(path) as photo:
        rgb = np.array(photo.convert("RGB"))
    return rgb, coco.annToMask(ann).astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "poster-demo-examples")
    args = parser.parse_args()
    coco = None
    annotations = args.data_root / "coco" / "annotations" / "instances_val2017.json"
    if annotations.is_file():
        from pycocotools.coco import COCO
        coco = COCO(str(annotations))

    prepared = []
    for case in json.loads((HERE / "samples.json").read_text()):
        if case["dataset"] == "coco-val2017":
            inputs = coco_example(args.data_root, coco, case)
        else:
            inputs = camouflage(args.data_root, case)
        if inputs is None:
            print(f"Skipped {case['title']}: source files are unavailable.")
            continue
        rgb, target = inputs
        key = case["key"]
        dest = args.out / key
        dest.mkdir(parents=True, exist_ok=True)
        # Match the JPEG encoding of the photo used for each saved comparison.
        photo = dest / "image.jpg"
        Image.fromarray(rgb).save(photo, quality=94)
        for _ in range(1, case.get("jpeg_passes", 1)):
            with Image.open(photo) as encoded:
                image = encoded.convert("RGB")
            image.save(photo, quality=94)
        Image.fromarray(target).save(dest / "truth.png")
        shutil.copyfile(HERE / "figures" / f"{key}.jpg", dest / "comparison.jpg")
        case["assets"] = {"image": f"{key}/image.jpg", "truth": f"{key}/truth.png",
                          "comparison": f"{key}/comparison.jpg"}
        prepared.append(case)

    if not prepared:
        raise SystemExit("No sample datasets found. Use Upload image in the live demo or open demo/saved.html.")
    temp = args.out / "gallery.tmp"
    temp.write_text(json.dumps({"images": prepared}, indent=2) + "\n")
    temp.replace(args.out / "gallery.json")
    print(f"Prepared {len(prepared)} examples in {args.out}.")


if __name__ == "__main__":
    main()
