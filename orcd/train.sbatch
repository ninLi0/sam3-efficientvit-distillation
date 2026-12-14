#!/bin/bash
#SBATCH -J sam3d-study
#SBATCH -p mit_preemptable
#SBATCH -G h100:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -o runs/slurm/%x-%j.out
# Submit from the project root. Override the partition and time as needed.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/orcd/env.sh"
cd "$REPO"
export OMP_NUM_THREADS=4
"$PY" distill/train_study.py "$@"
