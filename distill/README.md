# Train and evaluate EfficientViT-SAM-L0

[Reported results](../RESULTS.md) · [Recompute saved scores on CPU](experiment.md) · [ORCD setup](../orcd/README.md)

## Run the main experiment

From the repository root, preview every command without downloading data,
launching a job or writing files. The preview needs only Python.

```bash
python3 distill/train_study.py --dry-run
```

For fresh training, follow the [ORCD guide](../orcd/README.md) through the
GPU check. This sets up the pinned environment, vendor repositories,
released weights, datasets and training cache. Building the cache from
scratch requires access to the [SAM 3 checkpoint](../analysis/pilot/README.md#generate-teacher-labels).
Wait for label generation to finish before building the cache.

On the ORCD login node, submit the main comparison with one command.

```bash
sbatch orcd/train.sbatch
```

The job requests one H100. The [study runner](train_study.py) handles the following steps.

1. [Train a separate L0](train.py) on the 500 human masks using seed 100. Use its single
   mask prediction for each of the other 2,238 images to create self-labels.
2. Start each student from released L0. For each of seeds 1, 2 and 3, train
   Human-500, Human-500 plus self-labels, and Human-500 plus SAM 3 masks.
3. Score the nine students and released L0 on [COD10K test and NC4K](evaluate.py)
   and [COCO val2017](coco_eval.py). Compute [paired 95% intervals](compare.py)
   for the camouflage comparisons.

The Slurm log under `runs/slurm/` prints a new `runs/main-…/` directory.
Each attempt starts fresh. Inside it, `commands.json` records the plan,
`scores.csv` lists test results by run, and `compare-*.json` contains the
paired comparisons. The `eval/` and `coco/` folders hold the underlying
measurements. The generator and its labels are excluded from the score table.

On an allocated GPU with the same setup, the equivalent command is
`.venv/bin/python distill/train_study.py`. Use `--seeds 1 --skip-coco`
for a smaller comparison. A one-seed check does not reproduce a three-seed mean.

## Other experiments

Append these options to `sbatch orcd/train.sbatch`. Each study has its own
output directory. The optional `--skip-coco` flag skips full COCO scoring.

| Option | What runs |
|---|---|
| `--study smoke` | Two updates, then reload the checkpoint and score two pilot images to check the pipeline. |
| `--study controls` | Full tuning, 2% decoder tuning, only SAM 3 masks and all human masks, seed 1. |
| `--study pilot` | Human-500 encoder rates 3e-6, 1e-5 and 3e-5, then soft targets at temperatures 1, 2 and 4. Read each run’s `summary.json`. |
| `--study losses` | Hard, Soft, Pairs and Mixed with matched seeds 1–3. |
| `--study replication` | Hard and Mixed with seeds 4–6. Combine these rows with seeds 1–3 for the six-seed result. |
| `--study draw-A` or `--study draw-B` | Reassign the 500 human masks in memory, retrain the labeler, then compare the two students at seed 1. |
| `--study corners` | Train only the 512 box-corner parameters with and without COCO replay. Requires the extra preparation below. |

The frozen split has 300 pilot IDs. When selecting settings, we exclude one
photo also present in training, leaving 299. The alternative draws preserve
the same pilot and test images.

### Training settings

| Setting | Value |
|---|---|
| Initialization | Released EfficientViT-SAM-L0 |
| Optimizer | AdamW, betas 0.9 and 0.999, weight decay 0.1 except normalization and bias parameters |
| Updates | 2,000 with batch size 16 |
| Schedule | 100 warm-up steps, then cosine decay |
| Peak learning rates | 3e-5 for the image encoder, 1e-4 for the prompt encoder and mask decoder |
| Precision and clipping | bfloat16 autocast and gradient norm cap of 2 |
| Augmentation | Random horizontal flips and up to 10% box-edge jitter on half the examples |
| Main loss | 20 × binary cross-entropy + Dice loss + IoU-head mean squared error |

[The trainer](train.py) uses a single mask or the best of three at each
step, with equal probability. Training uses box prompts. At evaluation time
we use the model’s predicted IoU to rank candidates.

In the loss comparison, Hard uses the main loss. On SAM 3 examples, Soft
replaces binary cross-entropy with temperature-scaled KL divergence at
temperature 2. Mixed keeps binary cross-entropy and adds 0.25 times that KL
term. Pairs adds [a boundary-pair loss](boundary_pairs.py) to Soft. Human
supervision, Dice and the IoU targets stay fixed. The hard reference in
these runs is named `timing-human500+sam3` to keep it separate from the main study.

### Individual runs and checkpoints

On an allocated GPU, train one student with an unused output path.

```bash
.venv/bin/python distill/train.py --run human500+sam3 --seed 1 --out runs/human500+sam3-s1
```

Each training directory holds the configuration, loss log, summary, a
`model.pt` for camouflage evaluation and a plain `state_dict.pt` for COCO.
For an individual run, see [scoring commands](../orcd/README.md#score-checkpoints).
For a complete main study, point the [CPU comparison](experiment.md) at its
output directory with `--live --controls --runs PATH`.

### COCO retention experiments

Only the [box-corner pilot](train_corners.py) needs extra training images.
After ORCD setup, run `.venv/bin/python distill/replay_data.py prepare` once
on a node with internet access. It selects 384 COCO train2017 images, downloads
them from the COCO mirror and checks for overlap. Submit the corners study
after preparation finishes. Its two arms share the same frozen L0 predictions
and use 400 COCO development images for evaluation.

[Weight averaging](retention.py) is a separate evaluation after training.
On an allocated GPU, run the following for the released reference and a
trained checkpoint. Use a fresh output directory each time and set `STUDY`
to the main study directory printed in the job log.

```bash
.venv/bin/python distill/retention.py --out "$STUDY/released-reference"
.venv/bin/python distill/retention.py --weights "$STUDY/human500+sam3-s1/state_dict.pt" --out "$STUDY/averaged-s1"
```

This uses the fixed 55% encoder and 40% remaining trained weights and scores
the 4,600 COCO images excluded from weight selection. Compare those scores
with the released reference on the same 4,600 images.

## Inference benchmarks

The [benchmark script](inference_bench.py) times image encoding and a single
box prompt. The [recorded timings](../results/efficiency/inference.csv) cover
the H100 and laptop CPU.

## Check the implementation

Run `.venv/bin/python -m unittest discover -s tests -v` after installing the
dependencies. These CPU checks cover splits, loss terms, learning rates,
study dependencies and weight averaging. They need no checkpoints or datasets.
