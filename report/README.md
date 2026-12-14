# Final report

[Read the six-page report](mit-65940-final-report.pdf) · [Main LaTeX source](report.tex) · [Experiment results](../RESULTS.md)

To edit in Overleaf, upload `report.tex`, `neurips_2026.sty`, `assets/` and `tables/` together. Select `report.tex` as the main document.

The report uses the [NeurIPS 2026 style](neurips_2026.sty). To rebuild it
from the repository root with [Tectonic](https://tectonic-typesetting.github.io/), run

```bash
cd report
tectonic report.tex
```

The build writes `report.pdf` alongside the versioned PDF. The [figures](assets/)
and [table sources](tables/) are included, so rebuilding needs no training data.

| Table | LaTeX | Supporting measurements |
|---|---|---|
| 1 | [Test accuracy](tables/accuracy.tex) | [Per-seed scores](../results/main/test-by-seed.csv) |
| 2 | [Distillation losses](tables/distillation.tex) | [Matched runs](../results/followups/distillation-by-seed.csv) |
| 3 | [Weight averaging](tables/weight-averaging.tex) | [COCO retention](../results/followups/weight-averaging.csv) |
| 4 | [Inference efficiency](tables/inference.tex) | [Latency and memory](../results/efficiency/inference.csv) |
