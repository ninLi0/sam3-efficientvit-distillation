# Training and test results

**With the same training images, L0 learned more from SAM 3 masks than from
another L0’s masks.** It gained 2.00 mean IoU points on COD10K and 2.11 on NC4K.
Compared with the released L0, it lost 4.42 points on COCO boxes and 2.89 on
COCO clicks. Both drops exceeded our one-point limit.

[Final report](report/mit-65940-final-report.pdf) · [Final poster](poster/poster.pdf) · [Demo](demo/segmentation-demo.mp4) · [Browse measurements](results/) · [Train and evaluate](distill/README.md#run-the-main-experiment)

## Test accuracy

Scores are mean intersection over union (IoU) in percent. Higher is better.
COD10K (2,026 images) and NC4K (4,121) use tight boxes and the model’s
highest-ranked mask. COCO val2017 (5,000 images) tests a box and a single
foreground click separately.

| Model | COD10K | NC4K | COCO box | COCO one click |
|---|---:|---:|---:|---:|
| Released L0 | 72.43 | 78.91 | 78.50 | 55.32 |
| L0 with 500 human masks | 75.97 | 80.10 | 69.76 | 50.55 |
| + 2,238 masks from another L0 | 75.92 | 80.05 | 71.01 | 50.99 |
| **+ 2,238 masks from SAM 3** | **77.93** | **82.16** | **74.08** | **52.43** |
| SAM 3 teacher | 81.38 | 85.45 | — | — |

Each trained L0 row averages three runs. Both students started from the
released L0 and used the same 500 human masks. For the other 2,238 images,
we gave identical boxes to SAM 3 and to a separate L0 trained on the 500
human masks. The teacher was not evaluated on COCO.

### Gain from SAM 3 masks over L0 self-labels

| Test set | Seed 1 | Seed 2 | Seed 3 | Mean gain | 95% interval |
|---|---:|---:|---:|---:|---:|
| COD10K | +2.78 | +1.39 | +1.83 | +2.00 | +1.60 to +2.40 |
| NC4K | +2.51 | +1.76 | +2.06 | +2.11 | +1.86 to +2.38 |

Differences use unrounded scores. We averaged each image’s scores across
seeds and resampled matched images 10,000 times. The intervals describe
uncertainty across test images. The seed columns show variation across runs.

Run `uv run --script run_experiment.py --recorded` from the repository root to recompute
these means and intervals from the [per-image scores](results/main/box-iou.csv).

## Training

Each run used 2,000 AdamW updates with 16 images per batch, 100 warm-up
steps and cosine decay. Peak learning rates were 0.00003 for the image
encoder and 0.0001 elsewhere. We trained with box prompts only.

![Training loss fell in all three groups. Final 100-step means were 0.56 for human masks, 0.90 for self-labels and 1.02 for SAM 3 masks.](results/training/training-loss.png)

Each point averages 100 steps across three seeds. Shading spans the three
seed means for that window. The student trained on self-labels reached
a lower loss than the student trained on SAM 3 masks. The SAM 3 student
scored higher on both camouflage tests in every seed.

- [Run settings and losses](results/training/training-runs.csv) cover the nine main runs and three single-seed comparisons using SAM 3 alone, all human masks or 2% of L0’s parameters.
- [Training curves](results/training/training-curves.csv) give 25-step averages of total loss, mask loss (20 × binary cross-entropy + Dice) and IoU prediction error (MSE). Gradient norm and learning rate are sampled at the last step of each window.
- [Test scores by run](results/main/test-by-seed.csv) include boundary IoU and single-mask results. Match rows by run name. Blank cells indicate unmeasured or inapplicable values.

## Efficiency

In a [separate H100 training comparison](results/efficiency/h100-training.csv)
with seed 1, updating 0.69M decoder parameters reduced mean step time from
121.2 to 56.6 ms and peak allocated memory from 7.58 to 1.10 GiB. Accuracy
fell by 3.79 points on COD10K and 1.76 on NC4K.

| Model | H100 median | H100 p95 | CPU median |
|---|---:|---:|---:|
| Released L0 | 10.22 ms | 11.79 ms | 374 ms |
| L0 trained with SAM 3 masks, seed 1 | 10.40 ms | 12.07 ms | 372 ms |
| SAM 3 teacher | 26.82 ms | 27.87 ms | — |

[Inference timings](results/efficiency/inference.csv) cover one image and one
box, from preprocessing to the returned mask. We used 60 images, 120 trials
per model on H100 and 240 on four CPU threads. L0 ran in FP32 and SAM 3
used BF16 autocast. Timing excludes file reads and model loading.

Two [additional CPU tests](results/efficiency/cpu/) used the same 60 images.
For a new photo, changing the encoder memory layout and folding BatchNorm
into convolutions reduced the student's median time from 408 to 346 ms.
For a second or third box on the same photo, reusing image features reduced
the median from 380 to 42 ms. All 360 masks in the reuse test matched.

## Follow-up experiments

| Question | Finding | Recorded scores |
|---|---|---|
| What if the boxes are less precise? | At 20% shifts, gains over self-labels fell to 0.15 and 0.23 points. Both intervals included zero. | [Box shifts and overlap checks](results/main/paired-gains.csv) |
| Did the choice of 500 masks matter? | SAM 3 beat self-labels on both tests for two more random draws, each tested once. | [Mask selection](results/followups/mask-selection.csv) |
| Which temperature did we use? | Temperature 2 scored highest among 1, 2 and 4 on the 299-image COD10K pilot. | [Pilot scores](results/pilot/pilot-check.csv) |
| Did soft targets help? | In a separate H100 study, adding soft targets to hard masks gained 0.28 and 0.29 points across six seeds. Soft alone and boundary pairs were tested on seeds 1–3. | [Matched runs](results/followups/distillation-by-seed.csv) |
| Could we recover COCO accuracy? | Averaging trained and released weights met both limits for the SAM 3 student in all three seeds. It led the averaged self-trained student by 0.17 points on COD10K and tied to two decimals on NC4K. | [Weight averaging](results/followups/weight-averaging.csv) |

Paired camouflage scores follow COD10K, then NC4K. The `dedup` rows exclude
[test images matching training photos or scenes](analysis/test-overlap/README.md).
The weight comparison uses 4,600 COCO images excluded from weight selection.
We already knew the original models’ full COCO scores.
