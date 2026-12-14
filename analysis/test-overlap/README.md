# Test images that also appear in COD10K training

Both test sets contain images that also appear in COD10K's training set. Some are byte-for-byte copies filed under other names, even under other animal classes. Some are re-saved or resized copies, and some are consecutive shots of the same scene. The frozen training split excludes the two copies documented by SINet-V2.

| Test set | Images | With a copy in COD10K train | Deduplicated set |
|---|---|---|---|
| COD10K test | 2,026 | 15: 10 found automatically (7 byte copies, 3 re-saved or resized), 5 same-scene shots judged by eye | **2,011** |
| NC4K | 4,121 | 5: 4 found automatically (re-saved copies), 1 the same photo with a watermark | **4,116** |

Where their training copies sit in our split:
- **COD10K test:** 2 already excluded, 2 pilot, 2 human, 9 box-only.
- **NC4K:** 2 pilot, 3 box-only.

The two copies of an image often have different masks (mask IoU 0.25–1.0), so they were annotated separately.

## The rule

- **Headline numbers use the full test sets** (2,026 and 4,121), so they stay comparable with published results.
- We repeated the [main paired comparisons](../../results/main/paired-gains.csv) on the filtered sets (2,011 and 4,116 images). The field `excluded_from_deduplicated_set` in each overlap file lists the excluded images.
- **Training is unchanged.** The 300 / 500 / 2,238 split stays frozen.

## Effect on evaluation

The 15 excluded images represent 0.7% of COD10K test. Nine have a matching image in the box-only training split. Those matches could favor a model trained with extra teacher masks. Scoring both the full and deduplicated sets checks whether these matches affect the comparison.

## How they were found

`find_overlap.py` compares each test image with all 3,040 COD10K training images, using 64×64 grayscale thumbnails (also mirrored) and a difference hash.
- **Found automatically:** a correlation of at least 0.95.
- **Borderline:** a correlation between 0.80 and 0.95. A person judges each pair by eye as "same scene" or "unrelated", and the verdicts are kept in `manual-verdicts.json`. 69 pairs were judged on Nov 28.

**Limit:** a same-scene shot can still be missed if its thumbnail correlates below 0.80, for example after reframing or when the animal moved. Between 0.80 and 0.85, 2 of 46 pairs were the same scene, so a few more may sit lower.

## Files

| File | What it is |
|---|---|
| `find_overlap.py` | The scan. `--sheet tmp/x.png` draws the unreviewed borderline pairs, 10 per image. |
| `manual-verdicts.json` | The by-eye verdicts. |
| `overlap-cod10k-test.json`, `overlap-nc4k.json` | Every pair, with its split part, correlation and mask IoU, and the list to leave out. |

## Reproduce

```bash
.venv/bin/python analysis/test-overlap/find_overlap.py --test cod10k-test
```

```bash
.venv/bin/python analysis/test-overlap/find_overlap.py --test nc4k
```
