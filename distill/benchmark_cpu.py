"""Benchmark L0 on fresh images and repeated box prompts on four CPU threads."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch

import common as C
from box_inference import BoxModel, STUDENT
from inference_bench import SEED, cpu_name, inputs
from efficientvit.models.nn.ops import ConvLayer

# Each flag applies to the image encoder alone.
METHODS = {"base": (False, False), "fuse": (True, False),
           "layout": (False, True), "both": (True, True)}


def mask_iou(prediction, reference):
    union = np.count_nonzero(prediction | reference)
    return np.count_nonzero(prediction & reference) / union if union else 1.0


def variant(weights, fuse, channels_last):
    model = BoxModel(weights=weights, device="cpu")
    encoder = model.model.eval().image_encoder
    folded = 0
    if fuse:
        for layer in list(encoder.modules()):
            if isinstance(layer, ConvLayer) and isinstance(layer.norm, torch.nn.BatchNorm2d):
                layer.conv = torch.nn.utils.fuse_conv_bn_eval(layer.conv, layer.norm)
                layer.norm = None
                folded += 1
        if not folded:
            raise RuntimeError("No convolution and BatchNorm pairs found")
    if channels_last:
        encoder.to(memory_format=torch.channels_last)
        encoder.register_forward_pre_hook(
            lambda module, args: (args[0].contiguous(memory_format=torch.channels_last),))
    return model, folded


def warm_up(model, samples):
    for _, _, rgb, box in samples[:5]:
        model.set_image(rgb)
        model.predict(box)


def save(out, name, rows, summary):
    with (out / f"{name}.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (out / f"{name}.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")


def single_box(samples, weights, out, system):
    models = {k: variant(weights, *flags) for k, flags in METHODS.items()}
    masks = {(ds, key): (photo, mask) for ds in ("cod10k-test", "nc4k")
             for key, photo, mask in C.set_items(ds)}
    rows = []
    for model, _ in models.values():
        warm_up(model, samples)
    rng = random.Random(SEED)
    for i, (ds, key, rgb, box) in enumerate(samples):
        _, target, _, _ = C.L0H.load("cod10k", *masks[ds, key])
        # Rotate every four images so every method runs equally often in each position.
        if i % 4 == 0:
            order = list(models)
            rng.shuffle(order)
        order = order[1:] + order[:1]
        results = {}
        for method in order:
            model, _ = models[method]
            start = time.perf_counter()
            model.set_image(rgb)
            mask = model.predict(box)
            elapsed = 1000 * (time.perf_counter() - start)
            results[method] = mask, elapsed
        ref = results["base"][0]
        for position, (method, (mask, ms)) in enumerate(results.items()):
            rows.append(dict(dataset=ds, image=key, method=method, position=position, time_ms=ms,
                             iou=100 * mask_iou(mask, target), agreement=100 * mask_iou(mask, ref),
                             changed_pixels=int((ref != mask).sum())))
        if (i + 1) % 15 == 0:
            print(f"Single box: {i + 1}/{len(samples)}", flush=True)

    meta = dict(system, seed=SEED, checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                methods={})
    for name, (_, channels_last) in METHODS.items():
        subset = [r for r in rows if r["method"] == name]
        meta["methods"][name] = dict(
            folded=models[name][1], channels_last=channels_last,
            median_p95_ms=np.percentile([r["time_ms"] for r in subset], [50, 95]).round(3).tolist(),
            mean_iou=float(np.mean([r["iou"] for r in subset])),
            identical=sum(r["changed_pixels"] == 0 for r in subset),
            max_changed_pixels=max(r["changed_pixels"] for r in subset),
            min_agreement=min(r["agreement"] for r in subset))
    save(out, "single_box", rows, meta)


def measure(model, rgb, boxes, reuse):
    key = None
    masks, latency = [], []
    for box in boxes:
        start = time.perf_counter()
        # Include the cost of checking the image on every cache lookup.
        if reuse:
            current = (rgb.shape, rgb.dtype.str,
                       hashlib.sha256(memoryview(np.ascontiguousarray(rgb))).digest())
            if key != current:
                model.set_image(rgb)
                key = current
        else:
            model.set_image(rgb)
        masks.append(model.predict(box))
        latency.append(1000 * (time.perf_counter() - start))
    return masks, latency


def prompt_cache(samples, weights, out, system):
    prompts = {ds: C.load_boxes(ds) for ds in ("cod10k-test", "nc4k")}
    meta = dict(system, image_seed=SEED, timings="median and p95 in ms", models={})
    rows = []
    for name, path in [("released", None), ("trained-s1", weights)]:
        model = BoxModel(weights=path, device="cpu")
        warm_up(model, samples)
        for i, (dataset, key, rgb, box) in enumerate(samples):
            boxes = [box, *prompts[dataset][key]["0.1"][:2]]
            if len(boxes) != 3:
                raise ValueError(f"Missing shifted boxes for {key}")
            # Alternate which strategy runs first. Each starts with an empty cache.
            results = {reuse: measure(model, rgb, boxes, reuse) for reuse in (i % 2 == 0, i % 2 != 0)}
            same = [np.array_equal(x, y) for x, y in zip(results[False][0], results[True][0])]
            if not all(same):
                raise RuntimeError(f"Mismatching masks for {name} on {dataset}/{key}")
            row = dict(model=name, dataset=dataset, id=key, reuse_first=i % 2 == 0, identical=sum(same))
            for flag, method in [(False, "full"), (True, "reuse")]:
                row.update({f"{method}_{j}_ms": ms for j, ms in enumerate(results[flag][1])})
            rows.append(row)
            if (i + 1) % 15 == 0:
                print(f"Repeated prompts, {name}: {i + 1}/{len(samples)}", flush=True)

        features = model.predictor.features
        selected = [r for r in rows if r["model"] == name]
        stats = dict(images=len(selected), identical_masks=sum(r["identical"] for r in selected),
                     embedding_bytes=features.numel() * features.element_size(),
                     checkpoint_sha256=hashlib.sha256(model.checkpoint.read_bytes()).hexdigest())
        for method in ("full", "reuse"):
            data = np.array([[r[f"{method}_{p}_ms"] for p in range(3)] for r in selected])
            for label, values in [("first", data[:, 0]), ("later", data[:, 1:]), ("total", data.sum(axis=1))]:
                stats[f"{method}_{label}_ms"] = np.percentile(values, [50, 95]).round(3).tolist()
        meta["models"][name] = stats
        del model
    save(out, "prompt_cache", rows, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-weights", type=Path, default=STUDENT, help="Seed-1 L0 model.pt")
    parser.add_argument("--out", type=Path, help="New directory for measurements")
    args = parser.parse_args()
    if not args.student_weights.is_file():
        parser.error("Supply the seed-1 student with --student-weights. See results/efficiency/cpu/README.md.")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    for ds in ("cod10k-test", "nc4k"):
        if {key for key, _, _ in C.set_items(ds)} != set(C.load_boxes(ds)):
            parser.error(f"Expected the full {ds} test set. See distill/experiment.md.")
    samples = inputs()
    if args.out is None:
        (C.ROOT / "runs").mkdir(exist_ok=True)
        args.out = Path(tempfile.mkdtemp(prefix="cpu-bench-", dir=C.ROOT / "runs"))
    else:
        args.out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {args.out}", flush=True)
    system = dict(cpu=cpu_name(), threads=torch.get_num_threads(), torch=str(torch.__version__))
    prompt_cache(samples, args.student_weights, args.out, system)
    single_box(samples, args.student_weights, args.out, system)
    from analyze_cpu import analyze
    analyze(args.out, args.out / "paired.json")


if __name__ == "__main__":
    main()
