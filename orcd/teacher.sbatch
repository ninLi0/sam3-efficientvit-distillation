#!/bin/bash
# Generate SAM 3 teacher labels after downloading the pinned checkpoint.
# Submit from the ORCD project root with sbatch orcd/teacher.sbatch.
#SBATCH -J sam3d-teacher
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH --requeue
#SBATCH -o runs/slurm/%x-%j.out
set -euo pipefail
source "$SLURM_SUBMIT_DIR/orcd/env.sh"
cd "$REPO"
"$PY" distill/make_teacher_labels.py --summary runs/teacher-labels/summary.json
