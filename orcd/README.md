# MIT ORCD workflow

Use your own [ORCD Engaging account](https://orcd-docs.mit.edu/getting-started/)
and an approved project folder under your ORCD home. Jobs use your default
Slurm account unless you select another authorized allocation.

## Get the code

Clone this repository into your project folder on ORCD and open the
repository root in a login shell. Use a location with space for datasets,
model weights and training outputs. All commands below use relative paths.

## Set up models and datasets

```bash
bash orcd/setup.sh
```

This installs the pinned environment and checks the model, dataset, and
split versions. The setup provides released L0, L1, L2, and XL1 and the
COD10K, NC4K, and COCO inputs.

## Prepare labels and verify the GPU setup

If you have no training cache, follow the [SAM 3 label generation
guide](../analysis/pilot/README.md#generate-teacher-labels) and wait for
the teacher job to finish. Its masks, logits and metadata go under
`data/teacher/sam3-cod10k/`. Then submit the input check.

```bash
sbatch orcd/check.sbatch
```

This builds or loads `data/cache/cod10k-train-512.pt` and compares released
L0 with the fixed pilot reference. Confirm the check finished successfully
in `runs/slurm/` before training. Rebuild the cache in a fresh setup if
you change the teacher outputs.

## Train and score the students

```bash
sbatch orcd/train.sbatch
```

The [training guide](../distill/README.md) lists the full sequence,
a two-step smoke test and alternative studies. The default job requests a
single H100 on `mit_preemptable`. Override Slurm flags before the script
name if your allocation uses another partition. A completed main run
includes both camouflage and COCO scores. The commands below are for
scoring individual checkpoints separately.

## Score checkpoints

Save checkpoints under a unique `runs/<tag>/`. Use the same GPU type for
each comparison. Set the same `EVAL_RESULTS_DIR` for all models in one
comparison. Use a fresh folder for a separate experiment. To evaluate the released L0, run both commands.

```bash
sbatch --export=ALL,EVAL_RESULTS_DIR=runs/recheck orcd/eval.sbatch l0-original
sbatch --export=ALL,EVAL_RESULTS_DIR=runs/recheck orcd/coco.sbatch l0-original-orcd
```

For a trained model use its run tag in both jobs. The first job reads
`model.pt` for COD10K and NC4K. The second reads `state_dict.pt` for COCO
box and click scoring. The example writes to `runs/recheck/eval/` and
`runs/recheck/coco/`. If you omit `EVAL_RESULTS_DIR`, these jobs use
`runs/evaluation/` as their parent directory.

## Compare camouflage results

Once the evaluation jobs finish, run this command from the project root.
Pass the same results directory you used for scoring.

```bash
.venv/bin/python distill/compare.py --set cod10k-test --results-dir runs/recheck
```

Use `--set nc4k` for the NC4K comparison. The summaries are written in the
selected results directory.
