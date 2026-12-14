# Reproduce the tight-box experiment

Each image has a human mask and a fixed bounding box around it. Each model
predicts three masks from that box. We score the one with the highest predicted
IoU against the human mask. IoU is the area of overlap divided by the area
covered by either mask.

## Recompute the main comparison

From the repository root with [uv](https://docs.astral.sh/uv/) installed, run

```bash
uv run --script run_experiment.py
```

This command sets up NumPy in an isolated environment. With Python 3.10+
and NumPy already installed, use `python run_experiment.py` instead.
Neither path needs a GPU, ORCD, model weights or a dataset download.

The inputs are [per-image IoU scores](../results/main/box-iou.csv) from the H100
evaluations. Each row pairs the released L0 with nine fine-tuned checkpoints
on the same image. The scores are fractions between zero and one. The columns
for each training condition end in the training seed (1, 2 or 3).

| Column prefix | Training masks |
|---|---|
| released | Original L0 weights |
| human | 500 human masks |
| self | Same 500 plus 2,238 from an L0 trained on those 500 |
| sam3 | Same 500 plus 2,238 from SAM 3 on the same images and boxes |

The script checks the image IDs against the [fixed prompts](boxes/), averages
the three seeds per image and draws 10,000 paired bootstrap samples of images
with replacement (random seed 20261128). The 95% intervals reflect variation
across test images for these fixed runs. The recorded inputs are the first
`iou` value of each image in the original [evaluation](evaluate.py), which
corresponds to the tight box. These steps reproduce the camouflage comparison
in [the results summary](../RESULTS.md). They do not train a model
or run inference.

| Dataset | Images | SAM 3 labels | Self-labels | Difference in IoU points (95% CI) |
|---|---:|---:|---:|---:|
| COD10K test | 2,026 | 77.93% | 75.92% | +2.00 [1.60, 2.40] |
| NC4K | 4,121 | 82.16% | 80.05% | +2.11 [1.86, 2.38] |

Differences use the unrounded means. Every run prints its output path and
writes `summary.json` to a fresh folder under `runs/`. Set `--out PATH` to
choose a new folder. Existing folders are never reused.

## Run fresh predictions on CPU

For inference, use the project environment. The following setup uses
Linux, Python 3.13 and Git. It downloads the pinned upstream code, the
released model and both test datasets. Run it once from the project root.

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install torch==2.15.0 torchvision==0.29.2
uv pip install -r setup/requirements.txt
python setup/setup_vendor.py
python setup/download_checkpoints.py --only l0
python setup/download_data.py --only cod10k-test,nc4k
```

Run one of these commands in that environment.

| Command | Models |
|---|---|
| `python run_experiment.py --live --released-only` | Public L0 checkpoint alone |
| `python run_experiment.py --live` | Released L0 and the seed-1 SAM 3 student |
| `python run_experiment.py --live --controls` | Both models plus Human-500 and the self-trained student |

For the second and third commands, use the checkpoints from a [fresh main
study](README.md) with `--runs PATH` pointing at its output directory.
The default location for the student is
`runs/human500+sam3-s1/model.pt`. For the third, add
`runs/human500-s1/model.pt` and `runs/human500+self-s1/model.pt`.
Use `--runs PATH` or `--data PATH` to point to a different parent directory.
Use the regular Python command in this environment because the isolated
analysis command installs NumPy alone.

By default each live run samples eight images per dataset without replacement
using the same fixed seed. This small sample checks the pipeline. Use
`--limit 32` to change the sample size or `--full` for all 6,147 images.
The full run can take several hours on CPU. Live runs save the new per-image
scores as CSV files and record the checkpoint hashes in the JSON summary.
They use one box at a time on CPU and a single training seed. The main comparison uses
H100 evaluations and three seeds. Scores can differ even on the same image.
