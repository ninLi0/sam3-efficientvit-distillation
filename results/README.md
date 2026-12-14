# Recorded measurements

[Read the findings](../RESULTS.md) · [Recompute the main comparison](../distill/experiment.md#recompute-the-comparison-from-saved-scores) · [Train new models](../distill/README.md)

| Folder | Contents |
|---|---|
| [Main comparison](main/) | [Per-image IoU](main/box-iou.csv), [per-seed accuracy](main/test-by-seed.csv) and [paired gains with confidence intervals](main/paired-gains.csv) |
| [Training](training/) | [Run settings](training/training-runs.csv), [25-step loss averages](training/training-curves.csv) and [loss curves](training/training-loss.png) |
| [Efficiency](efficiency/) | [H100 training cost](efficiency/h100-training.csv), [H100 and CPU inference timing](efficiency/inference.csv) and [CPU optimizations](efficiency/cpu/) |
| [Follow-up studies](followups/) | [Soft targets and boundary pairs](followups/distillation-by-seed.csv), [two alternative mask selections](followups/mask-selection.csv) and [weight averaging](followups/weight-averaging.csv) |
| [Pilot and teacher](pilot/) | [Original domain comparison](pilot/pilot-summary.json), [299-image pilot check](pilot/pilot-check.csv), [teacher masks scored against human masks](pilot/teacher-sam3-cod10k.json) and [L0 reference for GPU setup](pilot/l0-original-pilot.json) |

## Reading the scores

- `box-iou.csv` stores IoU as a fraction from 0 to 1. The accuracy tables use percent and differences use percentage points.
- Match training and test rows by run name. For example, `human500+sam3-s1` is the first training seed with 500 human masks and 2,238 SAM 3 masks.
- COCO uses 5,000 validation images for the main comparison. The weight-averaging check uses the 4,600 images excluded from weight selection.
- The original pilot used 300 images per dataset. The 299-image check excludes one COD10K image that also appeared in training under another ID.

New runs write to the ignored `runs/` directory. The files here preserve the original measurements.
