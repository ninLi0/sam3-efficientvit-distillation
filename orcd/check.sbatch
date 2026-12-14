#!/bin/bash
# Check the training cache and compare released L0 with the fixed pilot reference.
# Submit from the project directory with sbatch orcd/check.sbatch.
#SBATCH -J sam3d-check
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o runs/slurm/%x-%j.out
set -euo pipefail
source "$SLURM_SUBMIT_DIR/orcd/env.sh"
cd "$REPO"
echo "job $SLURM_JOB_ID on $(hostname), start $(date -Is)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"$PY" - <<'EOF'
import time, torch
t = time.time()
print("torch", torch.__version__, "CUDA", torch.version.cuda, "|", torch.cuda.get_device_name(0), "| bf16", torch.cuda.is_bf16_supported())
x = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
for _ in range(10): y = x @ x  # warm-up: cuBLAS setup and clock ramp
torch.cuda.synchronize(); t0 = time.time()
for _ in range(100): y = x @ x
torch.cuda.synchronize(); print(f"bf16 matmul {100 * 2 * 8192**3 / (time.time() - t0) / 1e12:.0f} TFLOPS")
import sys; sys.path.insert(0, "distill"); import data as D
items = D.load_cache(); print(f"training cache: {len(items)} images, loaded in {time.time() - t:.0f} s")
EOF
tag=l0-original-orcd-${SLURM_JOB_ID}
"$PY" distill/evaluate.py --set pilot --tag "$tag" --check-cpu 20 --out runs/check > /dev/null
"$PY" - "runs/check/$tag-pilot.json" results/pilot/l0-original-pilot.json <<'EOF'
import json, sys
import numpy as np
a, b = (json.load(open(p)) for p in sys.argv[1:])
ra, rb = ({r["id"]: r for r in x["records"]} for x in (a, b))
assert ra.keys() == rb.keys(), "different images"
d = np.array([np.abs(np.array(ra[i]["iou"]) - np.array(rb[i]["iou"])) for i in ra])
print(f"{a['device']} vs {b['device']}: {len(ra)} images x {d.shape[1]} boxes;"
      f" top-ranked IoU differs by mean {d.mean():.2e}, max {d.max():.2e};"
      f" exact-box mean IoU {a['summary_full']['iou']['exact']:.4f} vs {b['summary_full']['iou']['exact']:.4f}")
EOF
echo "end $(date -Is)"
