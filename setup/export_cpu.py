"""Export the CPU comparison from a completed main study and the original test inputs."""
import argparse
import json
import shutil
from importlib.metadata import distribution
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "distill")]
from run_experiment import ARMS, EXPECTED, SEED, fingerprint, test_ids
import common as C
from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor


class BoxSegmenter(torch.nn.Module):
    """Run the image encoder, box prompt encoder and top-ranked mask decoder."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, box, size):
        model = self.model
        embedding = model.image_encoder(image)
        sparse, dense = model.prompt_encoder(points=None, boxes=box, masks=None)
        masks, quality = model.mask_decoder(
            image_embeddings=embedding, image_pe=model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=True,
        )
        best = masks.index_select(1, quality.argmax(dim=1))
        logits = model.postprocess_masks(best, (size[0], size[1]), (size[2], size[3]))
        return logits[0, 0] > model.mask_threshold


def export_inputs(out, model):
    predictor = EfficientViTSamPredictor(model)
    records = []
    example = None
    for name in EXPECTED:
        ids = sorted(np.random.default_rng(SEED).choice(test_ids(name), 8, replace=False).tolist())
        boxes = C.load_boxes(name)
        photos, masks = [ROOT / d for d in C.SETS[name][:2]]
        for key in ids:
            rgb, target, _, ref = C.L0H.load("cod10k", photos / f"{key}.jpg", masks / f"{key}.png")
            box = boxes[key]["0.0"][0]
            if not np.array_equal(box, ref) or rgb.shape[:2] != target.shape:
                raise ValueError(f"Unexpected prompt or mask for {key}")
            predictor.set_image(rgb)
            image = model.transform(rgb).unsqueeze(0)
            prompt = torch.tensor(predictor.apply_boxes(np.array(box)), dtype=torch.float32)
            size = torch.tensor([*predictor.input_size, *predictor.original_size], dtype=torch.int64)
            dest = out / f"{name}-{len(records):02d}.npz"
            np.savez_compressed(dest, image=image.numpy(), box=prompt.numpy(),
                                size=size.numpy(), target=target)
            records.append({"dataset": name, "image_id": key, "file": dest.name,
                            "sha256": fingerprint(dest)})
            if example is None:
                example = (image, prompt, size)
    return records, example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Completed main study directory")
    parser.add_argument("--out", type=Path, default=ROOT / "data/cpu-study")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {"version": 1, "sample_seed": SEED, "training_seed": 1, "models": {}}
    for arm in ("released", "self", "sam3"):
        weights = C.L0_CKPT if arm == "released" else args.runs / (ARMS[arm] + "-s1") / "model.pt"
        model = C.load_l0(None if arm == "released" else weights, device="cpu")
        if arm == "released":
            manifest["images"], example = export_inputs(args.out, model)
        dest = args.out / f"{arm}.onnx"
        print(f"Exporting {arm} to {dest}", flush=True)
        torch.onnx.export(BoxSegmenter(model).eval(), example, dest,
                          input_names=["image", "box", "size"], output_names=["mask"],
                          opset_version=17, dynamo=False, external_data=False)
        manifest["models"][arm] = {"file": dest.name, "sha256": fingerprint(dest),
                                   "checkpoint_sha256": fingerprint(weights)}
    shutil.copyfile(ROOT / "vendor/efficientvit/LICENSE", args.out / "EfficientViT-LICENSE.txt")
    license_text = distribution("segment-anything").read_text("LICENSE")
    if license_text:
        (args.out / "SAM-LICENSE.txt").write_text(license_text, encoding="utf-8")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
