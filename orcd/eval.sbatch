#!/bin/bash
# Score models on COD10K test and NC4K.
# Usage: sbatch orcd/eval.sbatch <tag> [<tag> ...]
# Tags: l0-original, l1-original, l2-original, sam3-original, or a run directory with model.pt.
# Add --array to assign one tag per task. Set EVAL_RESULTS_DIR for separate outputs.
#SBATCH -J sam3d-eval
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH -o runs/slurm/%x-%j.out
set -euo pipefail
source "$SLURM_SUBMIT_DIR/orcd/env.sh"
cd "$REPO"
echo "job $SLURM_JOB_ID on $(hostname), start $(date -Is), restart ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
out="${EVAL_RESULTS_DIR:-runs/evaluation}/eval"
tags=("$@")
[ -z "${SLURM_ARRAY_TASK_ID:-}" ] || tags=("${tags[$SLURM_ARRAY_TASK_ID]}")
for tag in "${tags[@]}"; do
  case $tag in
    l0-original|l1-original|l2-original|sam3-original) args=(--model "${tag%-original}") ;;
    *) [ -f "runs/$tag/model.pt" ] || { echo "no runs/$tag/model.pt" >&2; exit 1; }; args=(--weights "runs/$tag/model.pt") ;;
  esac
  for set in cod10k-test nc4k; do
    echo "$(date +%H:%M:%S) eval $tag $set -> $out/$tag-$set.json"
    "$PY" distill/evaluate.py --set "$set" --tag "$tag" --check-cpu 5 --out "$out" "${args[@]}"
  done
done
echo "end $(date -Is)"
