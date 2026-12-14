# Study design and checks

| Question | Method | Evidence |
|---|---|---|
| Where does released L0 struggle? | [Test tight and shifted boxes](headroom/eval_l0_headroom.py) | [Poster](../poster/poster.pdf) |
| Why train on camouflage? | [Compare three models on identical boxes](pilot/PILOT-PLAN.md) | [Pilot scores](../results/pilot/pilot-summary.json) · [299-image COD10K check](../results/pilot/pilot-check.csv) |
| Does overlap with training affect the result? | [Identify copies and matching scenes](test-overlap/README.md) | [Gains on the full and filtered test sets](../results/main/paired-gains.csv) |

The pet evaluation excludes [empty annotations](headroom/pets/invalid-trimaps.json)
that cannot define a box. The overlap check uses
[manual classifications](test-overlap/manual-verdicts.json) for borderline
image pairs so the filtered comparison can be reproduced.

The [frozen splits](../splits/) identify which images belong to each group.
The [pilot guide](pilot/README.md) explains how to reproduce the comparison
and generate SAM 3 labels for training.
