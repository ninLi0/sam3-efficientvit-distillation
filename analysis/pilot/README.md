# Domain selection and teacher labels

We compared released L0, SAM 2.1-L, and SAM 3 on 300 pilot images from
COD10K and 300 from DIS5K. We used fixed prompts and selected the domain
from the gap between SAM 3's single mask and L0's top-ranked mask.

| Domain | Released L0 | SAM 3 | Difference |
|---|---:|---:|---:|
| COD10K | 73.8 | 82.8 | +9.1 |
| DIS5K | 76.4 | 71.8 | −4.7 |

Scores are mean IoU points. The COD10K advantage led to the camouflage
training experiment. See the [pilot protocol](PILOT-PLAN.md) and
[recorded scores](../../results/pilot/pilot-summary.json).

The [overlap check](../../results/pilot/pilot-check.csv) excluded one COD10K
photo also present in training. The remaining 299 images gave the same
domain choice.

To recompute the original comparison from the saved per-image scores, run
this command from the repository root. It writes `runs/pilot/pilot-summary.json`.

```bash
.venv/bin/python analysis/pilot/eval_pilot.py compare --input results/pilot
```

## Generate teacher labels

Use the [ORCD environment](../../orcd/README.md#mit-orcd-workflow).
Request access to [Meta's SAM 3 checkpoint](https://huggingface.co/facebook/sam3)
with your own Hugging Face account. From the project root, load the ORCD
environment before authenticating and downloading the pinned checkpoint.
This keeps the Hugging Face credentials and cache in the project directory.

```bash
source orcd/env.sh
.venv/bin/hf auth login
.venv/bin/python setup/download_checkpoints.py --only sam3
sbatch orcd/teacher.sbatch
```

The generator uses the frozen split and writes image-level masks, logits, and
metadata under `data/teacher/sam3-cod10k/`. The original
[label-generation record](../../results/pilot/teacher-sam3-cod10k.json)
records the upstream SAM 3 revision, checkpoint fingerprint, and
per-image validation scores.
