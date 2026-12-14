# Distilling SAM 3 into EfficientViT-SAM for Camouflaged Object Segmentation

Samantha Shih · Linjian Ni · Daniel Harianto

MIT 6.5940 · TinyML and Efficient AI Computing

[Final poster](poster/poster.pdf) · [37-second demo](demo/segmentation-demo.mp4) · [Results](RESULTS.md) · [Experiment guide](distill/experiment.md)

Can a larger model teach a small model to outline camouflaged objects?
We fine-tuned EfficientViT-SAM-L0 on 500 human masks and 2,238 additional images.
For each additional image, we gave the same box to SAM 3 and to a separate
L0 trained on the 500 examples. We then trained two students, one with each
set of generated masks.

With tight boxes, **the student trained on SAM 3 masks gained 2.00 points
on COD10K and 2.11 on NC4K** over the student trained on L0 masks. We measured
mean intersection over union (IoU), which scores how closely a predicted mask
matches the human outline.

The SAM 3 student kept the original L0 architecture. Its median inference
time was 10.40 ms per image and box on an H100, compared with 10.22 ms for
released L0. On everyday objects in COCO, it lost 4.42 points with box prompts
and 2.89 with single clicks relative to released L0.

![A chameleon among leaves. The model trained with SAM 3 masks traces the animal more closely.](poster/img/cod10k-test-gain/comparison.jpg)

*One selected COD10K example. From left to right, the box prompt, human mask,
L0 trained on 500 human masks (5.0% IoU), and L0 with added SAM 3 masks (82.1% IoU).*

## Try the demo

[Watch the video](demo/segmentation-demo.mp4) or download the repository and open
[`demo/saved.html`](demo/saved.html) in a browser. The saved comparisons work
offline. The [live CPU demo](demo/README.md#live-cpu-demo) lets you draw a box
on your own image. It requires the released L0 weights and a student checkpoint
from training. The repository includes neither checkpoint.

## Reproduce the results

**Check the main finding on a laptop.** From the repository root with
[uv](https://docs.astral.sh/uv/) installed, run

```bash
uv run --script run_experiment.py
```

This recomputes the means and paired 95% confidence intervals from
recorded scores for 6,147 test images. It needs no model weights or GPU.
The [experiment guide](distill/experiment.md) also covers fresh CPU predictions.

**Train and evaluate on one GPU.** Follow the [MIT ORCD setup](orcd/README.md)
to download the datasets, generate teacher labels and check the training cache.
Label generation requires access to the SAM 3 checkpoint. Then submit the study
from the project root.

```bash
sbatch orcd/train.sbatch
```

This trains the self-label generator and nine students, then scores the students
and released L0 on COD10K, NC4K and COCO. Preview the commands without submitting
a job with `python3 distill/train_study.py --dry-run`.

## Repository guide

| Looking for | Start here |
|---|---|
| Findings and measurements | [Results summary](RESULTS.md) · [Scores, training curves and timings](results/) |
| Poster and demo | [Poster PDF and source](poster/) · [Video, saved examples and live demo](demo/) |
| Data and study design | [Datasets and checkpoints](data/) · [Frozen splits](splits/) · [Pilot and overlap checks](analysis/) |
| Training and evaluation | [Training guide](distill/) · [ORCD jobs](orcd/) · [CPU tests](tests/test_training.py) |

The [recorded results](results/) are versioned. New experiment outputs go to
`runs/`, which Git ignores.
