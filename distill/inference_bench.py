"""Time image setup and one exact box prompt on CUDA or CPU."""

import argparse
import gc
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

import common as C
from box_inference import STUDENT, BoxModel

SEED = 65940


def benchmark_models(student_weights):
    student_label = "distilled-l0-seed-1" if student_weights == STUDENT.resolve() else "distilled-l0"
    return (
        ("released-l0", "l0", None),
        (student_label, "l0", student_weights),
        ("released-l1", "l1", None),
        ("released-l2", "l2", None),
        ("sam3-teacher", "sam3", None),
    )


def inputs():
    rng = random.Random(SEED)
    chosen = []
    for dataset in ("cod10k-test", "nc4k"):
        excluded = C.dedup_ids(dataset)
        boxes = C.load_boxes(dataset)
        items = [row for row in C.set_items(dataset) if row[0] not in excluded]
        for image_id, image_path, mask_path in rng.sample(items, 30):
            rgb, _, _, _ = C.L0H.load("cod10k", image_path, mask_path)
            chosen.append((dataset, image_id, rgb, boxes[image_id]["0.0"][0]))
    rng.shuffle(chosen)
    return chosen


def percentiles(samples):
    return {key: round(float(value), 4) for key, value in
            zip(("median_ms", "p95_ms"), np.percentile(samples, (50, 95)))}


def measure(model, images):
    on_cuda = model.device == "cuda"
    for _, _, rgb, box in images[:5]:
        model.set_image(rgb)
        model.predict(box)
    if on_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    setup, prompt, total = [], [], []
    for _, _, rgb, box in images * 2:
        start = time.perf_counter()
        model.set_image(rgb)
        if on_cuda:
            torch.cuda.synchronize()
        encoded = time.perf_counter()
        mask = model.predict(box)
        if on_cuda:
            torch.cuda.synchronize()
        finish = time.perf_counter()
        assert mask.shape == rgb.shape[:2] and mask.dtype == np.bool_
        setup.append((encoded - start) * 1000)
        prompt.append((finish - encoded) * 1000)
        total.append((finish - start) * 1000)
    result = {
        "parameters": sum(p.numel() for p in model.model.parameters()),
        "checkpoint_bytes": model.checkpoint.stat().st_size,
        "fp32_parameter_bytes": sum(p.numel() * p.element_size() for p in model.model.parameters()),
        "precision": model.precision,
        "image_setup": percentiles(setup),
        "one_exact_box": percentiles(prompt),
        "image_to_mask": percentiles(total),
        "measurements_ms": {"setup": setup, "prompt": prompt, "total": total},
    }
    if on_cuda:
        result["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    return result


def cpu_name():
    path = Path("/proc/cpuinfo")
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--reverse-model-order", action="store_true",
                        help="repeat the CPU benchmark with distilled L0 first")
    parser.add_argument("--student-weights", type=Path, default=STUDENT,
                        help="distilled L0 checkpoint (relative to the working directory or absolute)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    on_cuda = args.device == "cuda"
    if on_cuda and args.reverse_model_order:
        parser.error("--reverse-model-order requires --device cpu")
    if args.out is None:
        if on_cuda:
            file = "inference.json"
        else:
            file = "inference-cpu-reverse.json" if args.reverse_model_order else "inference-cpu.json"
        args.out = C.ROOT / "runs/inference-bench" / file
    torch.set_num_threads(4)
    if not on_cuda:
        torch.set_num_interop_threads(1)
    shapes = inputs()
    result = {
        "device": torch.cuda.get_device_name() if on_cuda else cpu_name(),
        "torch": str(torch.__version__),
        "seed": SEED, "warmup": 5, "repeats": 2, "batch_size": 1,
        "protocol": ("Decode RGB before the timed section. Image setup includes preprocessing and encoding. "
                     "Prompt time includes top-score selection and copying the original-size mask to host. "
                     "Exclude model load and disk I/O. " +
                     ("Synchronize after each CUDA stage." if on_cuda else "Use synchronous CPU calls.")),
        "images": [{"dataset": s, "id": i, "hw": list(img.shape[:2])} for s, i, img, _ in shapes],
        "models": {},
    }
    if not on_cuda:
        result.update(backend="cpu", platform=platform.release(), torch_threads=torch.get_num_threads(),
                      torch_interop_threads=torch.get_num_interop_threads())
    models = benchmark_models(args.student_weights.resolve())
    if not on_cuda:
        models = models[:2]
    if args.reverse_model_order:
        models = tuple(reversed(models))
    for label, arch, weights in models:
        print(f"Timing {label} on {args.device}", flush=True)
        model = BoxModel(arch, weights, device=args.device)
        summary = measure(model, shapes)
        with model.checkpoint.open("rb") as f:
            summary["checkpoint_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        checkpoint = model.checkpoint
        summary["checkpoint"] = str(checkpoint.relative_to(C.ROOT)) if checkpoint.is_relative_to(C.ROOT) else checkpoint.name
        result["models"][label] = summary
        print(label, summary["image_to_mask"], flush=True)
        del model
        gc.collect()
        if on_cuda:
            torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(args.out)


if __name__ == "__main__":
    main()
