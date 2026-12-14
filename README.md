# Distilling SAM 3 into EfficientViT-SAM for Camouflaged Object Segmentation

Samantha Shih · Linjian Ni · Daniel Harianto

MIT 6.5940 · TinyML and Efficient AI Computing

[Final report (PDF)](report/mit-65940-final-report.pdf) · [Final poster](poster/poster.pdf) · [37-second demo](demo/segmentation-demo.mp4) · [Results](RESULTS.md) · [CPU experiment](#run-the-cpu-experiment) · [Full training](distill/README.md#run-the-main-experiment)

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
from training. The live demo uses PyTorch checkpoints, separate from the CPU experiment below.

## Run the CPU experiment

Run all three L0 models on the same 16 test images. This takes a laptop CPU
and an internet connection for the first run. No GPU, account or ORCD access
is required.

1. On GitHub, select **Code → Download ZIP** and extract the ZIP file.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), a Python package manager.
3. Open a terminal in the extracted folder that contains `run_experiment.py`.
4. Run this command.

   ```bash
   uv run --script run_experiment.py
   ```

The first run downloads [three L0 models](https://github.com/ninLi0/sam3-efficientvit-distillation/releases/tag/cpu-v1)
(about 400 MiB total), 16 photos and their human masks. Each run makes
**48 fresh predictions** from identical box prompts. It prints mean IoU for
pretrained L0 and the two students, then saves the per-image scores and
a `summary.json` file in a new folder under `runs/`.

This [small experiment](distill/experiment.md) uses eight images per dataset
and one training seed. The [results in the report](RESULTS.md) use all
6,147 camouflage test images and three training seeds.

## Train and evaluate the full study

The [training and evaluation script](distill/train_study.py) trains a model to
generate self-labels, then trains nine students across three seeds. It evaluates
the students and pretrained L0 on COD10K, NC4K and COCO. Each run writes fresh
scores and paired comparisons to a new folder under `runs/`.

**On Linux with a CUDA GPU**, follow the [setup instructions](distill/README.md#setup-without-orcd)
to prepare the data, weights and training cache. The GPU must support bfloat16.
Run the study from the source repository with

```bash
.venv/bin/python distill/train_study.py
```

**On MIT ORCD**, complete the [ORCD setup](orcd/README.md) and submit the
same study as one GPU job.

```bash
sbatch orcd/train.sbatch
```

Both setups require access to the [SAM 3 checkpoint](https://huggingface.co/facebook/sam3)
to generate teacher labels. To preview the steps without running them, use
`python3 distill/train_study.py --dry-run`.

## Optional check of the published statistics

To recompute the means and paired 95% confidence intervals for all 6,147
images from the [saved scores](results/main/box-iou.csv), run

```bash
uv run --script run_experiment.py --recorded
```

This option skips training and inference. It needs no model or dataset downloads.

## Repository guide

| Looking for | Start here |
|---|---|
| Findings and measurements | [Results summary](RESULTS.md) · [Scores, training curves and timings](results/) |
| Report | [Six-page PDF](report/mit-65940-final-report.pdf) · [LaTeX source and figures](report/) |
| Poster and demo | [Poster PDF and source](poster/) · [Video, saved examples and live demo](demo/) |
| Data and study design | [Datasets and checkpoints](data/) · [Frozen splits](splits/) · [Pilot and overlap checks](analysis/) |
| Training and evaluation | [Training guide](distill/) · [ORCD jobs](orcd/) · [CPU tests](tests/test_training.py) |

The [recorded results](results/) are versioned. New experiment outputs go to
`runs/`, which Git ignores.
