#!/bin/bash
# Score COCO val2017 with box and one-click prompts.
# Usage: sbatch orcd/coco.sbatch <tag> [<tag> ...]
# Tags: l0-original-orcd, xl1-original, or a run directory with state_dict.pt.
# Add --array to assign one tag per task. Set EVAL_RESULTS_DIR for separate outputs.
#SBATCH -J sam3d-coco
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH -o runs/slurm/%x-%j.out
set -euo pipefail
source "$SLURM_SUBMIT_DIR/orcd/env.sh"
cd "$REPO"
echo "job $SLURM_JOB_ID on $(hostname), start $(date -Is), restart ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
out="${EVAL_RESULTS_DIR:-runs/evaluation}/coco"
tags=("$@")
[ -z "${SLURM_ARRAY_TASK_ID:-}" ] || tags=("${tags[$SLURM_ARRAY_TASK_ID]}")
# torchrun chooses a free port for each evaluator process.
for tag in "${tags[@]}"; do
  case $tag in
    l0-original-orcd) args=(--model l0) ;;
    xl1-original) args=(--model xl1 --weights data/checkpoints/efficientvit_sam_xl1.pt) ;;
    *) [ -f "runs/$tag/state_dict.pt" ] || { echo "no runs/$tag/state_dict.pt" >&2; exit 1; }
       args=(--weights "runs/$tag/state_dict.pt") ;;
  esac
  echo "$(date +%H:%M:%S) coco $tag -> $out/$tag.json"
  "$PY" distill/coco_eval.py --tag "$tag" --out "$out" "${args[@]}"
done
echo "end $(date -Is)"
