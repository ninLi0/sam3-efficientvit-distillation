"""COCO no-regression check with EfficientViT-SAM's official evaluator (vendor/efficientvit/eval_sam_model.py, unchanged).

Runs it on COCO val2017 (data/coco, setup/download_data.py --only coco) with ground-truth boxes and with one click
(its Clicker), through torchrun on one GPU, and saves the mean IoU it prints (all / large / medium / small objects,
in percent) to runs/evaluation/coco/<tag>.json.

Usage: .venv/bin/python distill/coco_eval.py --tag l0-original
       .venv/bin/python distill/coco_eval.py --weights runs/<run>/state_dict.pt --tag <run>
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
L0 = ROOT / "data/checkpoints/efficientvit_sam_l0.pt"
LINE = re.compile(r"all=([\d.]+), large=([\d.]+), medium=([\d.]+), small=([\d.]+)")


def run(weights, prompt, port, model="l0"):
    rendezvous = ["--standalone"] if port is None else [f"--master_port={port}"]
    cmd = [str(ROOT / ".venv/bin/torchrun"), "--nproc_per_node=1", *rendezvous,
           str(ROOT / "vendor/efficientvit/eval_sam_model.py"), "--model", model, "--weight_url", str(weights.resolve(strict=True)),
           "--prompt_type", prompt, "--num_click", "1", "--dataset", "coco",
           "--image_root", str(ROOT / "data/coco/val2017"),
           "--annotation_json_file", str(ROOT / "data/coco/annotations/instances_val2017.json"), "--num_workers", "4"]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT / "vendor/efficientvit")
    m = LINE.search(p.stdout)
    if p.returncode or not m:
        raise SystemExit(f"{prompt}: evaluator failed (exit {p.returncode})\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}")
    return {"all": float(m[1]), "large": float(m[2]), "medium": float(m[3]), "small": float(m[4]),
            "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=L0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/evaluation/coco")
    ap.add_argument("--port", type=int, help="override the automatic local rendezvous port outside Slurm")
    ap.add_argument("--model", default="l0", choices=["l0", "l1", "l2", "xl1"])
    args = ap.parse_args()
    # Let torchrun choose a free port for each Slurm task.
    port = None if "SLURM_JOB_ID" in os.environ else args.port
    point_port = None if port is None else port + 1
    out = {"tag": args.tag, "model": args.model,
           "weights": str(args.weights.relative_to(ROOT) if args.weights.is_relative_to(ROOT) else args.weights),
           "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
           "evaluator": "vendor/efficientvit/eval_sam_model.py (unchanged), COCO val2017 instances, mean IoU in percent",
           "box": run(args.weights, "box", port, args.model),
           "point_1_click": run(args.weights, "point", point_port, args.model)}
    path = args.out / f"{args.tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(out, indent=1) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
