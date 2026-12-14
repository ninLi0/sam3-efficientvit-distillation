# Pilot protocol and domain selection

We fixed the domain selection rule on November 20, 2026, before evaluating
SAM 3. This summary describes the original pilot and the later overlap check.

## Decision rule

On each image, subtract the IoU of L0’s highest-ranked mask from the IoU
of SAM 3’s single mask. Give both models the same tight box. Average the
differences within each dataset and choose the dataset with the larger
mean difference. The choice holds even if both intervals include zero.

The paired 95% bootstrap interval uses 10,000 draws of images with replacement.
We treat a lead as statistically significant when the interval lies above zero.
The [pilot results](../../results/pilot/pilot-summary.json) include the
per-domain comparisons and the selection.

## Images and prompts

The [split script](make_split.py) used seeds 20261120 for COD10K and
20261121 for DIS5K. After two known test duplicates were excluded, the
COD10K pool contained 3,038 images. The DIS5K pool contained 3,000 DIS-TR
images. In each pool we reserved 300 IDs for the pilot and 500 for human
masks. The remaining images had box prompts.

One COD10K photo appeared under different IDs in training and the pilot.
The [299-image check](../../results/pilot/pilot-check.csv) excluded it and
gave the same domain choice.

The tight box encloses the full reference mask, including disconnected
parts. We also sampled five boxes at each of three jitter levels (5%, 10%
and 20%). Each edge moves independently by a uniform offset bounded by the
chosen fraction of the box width or height. We clip the result to the image.
All models use the stored [COD10K](boxes-cod10k.json) and
[DIS5K](boxes-dis5k.json) prompts.

## Model settings

The original pilot ran on MPS. Released L0 and SAM 2.1-L used float32.
SAM 3 used bfloat16 autocast and its interactive box predictor. The
[compatibility layer](sam3_compat.py) applies runtime fixes to the pinned
upstream code. We used SAM 3’s default single-mask behavior, including
fallback for unstable predictions and filling holes of up to 256 pixels
at low resolution. The teacher masks use a logit threshold of zero.

## Secondary comparisons

We also examined boundary IoU, shifted boxes, single masks, ranked masks,
SAM 2.1-L, the fraction of images below 90% IoU and inference time. The
best of three masks selected using ground truth gives an oracle upper
bound. For the multi-part check, a mask must contain at least two
8-connected components, each holding at least 1% of the mask area.
Only the tight-box comparison above determined the training domain.

## Validation criteria

The protocol calls for comparing the wrapper with Meta’s predictor on
identical images and prompts, then comparing MPS with CPU on ten images
per domain under bfloat16 autocast. The thresholds are mean mask agreement
of at least 0.99 IoU on tight boxes and mean absolute IoU change below
0.005 across the 320 prompts. The CUDA check uses the same 20 images.
