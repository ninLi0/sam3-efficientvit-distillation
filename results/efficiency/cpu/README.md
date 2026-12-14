# CPU benchmarks for Section 6

These tests measure two ways to speed up box prompts on EfficientViT-SAM-L0.
We used four CPU threads on an Intel Core i9-11980HK, batch size one and
60 photos (30 COD10K test, 30 NC4K). Both tests use the same [image
selection](../../../distill/inference_bench.py) with seed 65940 and exclude
known training overlaps. The student is the seed-1 model trained with SAM 3
binary masks, before weight averaging.

## A new photo

How long does the student take to outline an object from one tight box?
Channels-last stores the color or feature channels next to each other in memory.
Folding combines each eligible convolution with its following BatchNorm layer
so the encoder can compute both in one operation. We tested these changes
separately and together, using the same weights and boxes.

| Encoder | Median (ms) | 95th percentile (ms) | Masks identical to baseline | Most pixels changed in one mask |
|---|---:|---:|---:|---:|
| Original | 408.4 | 466.4 | 60/60 | 0 |
| Fold 36 BatchNorm layers | 395.7 | 470.6 | 48/60 | 8 |
| Channels-last | 366.6 | 425.7 | 44/60 | 10 |
| Both | 346.4 | 393.2 | 40/60 | 8 |

Together the changes reduced median latency by **15.2%**. The mean IoU
rounded to 84.90% for all four variants on this sample. This small check
does not establish equal accuracy across the full test sets.

[Per-image measurements](single_box.csv) · [Summary and checkpoint hash](single_box.json)

## Another box on the same photo

After the first box, the model can reuse the image encoder output. We compared
recomputing it on every box with keeping one 4 MiB feature tensor per model.
Each photo received one tight box followed by two fixed boxes with up to 10%
jitter. The reuse time includes checking the image contents each time.

| Model | Later box, recompute | Later box, reuse | All three boxes, recompute | All three boxes, reuse |
|---|---:|---:|---:|---:|
| Pretrained L0 | 373.3 ms | 40.7 ms | 1,124.3 ms | 462.5 ms |
| Student | 380.5 ms | 42.3 ms | 1,142.7 ms | 464.5 ms |

All **360 masks** matched pixel for pixel across the two strategies.
The student's median speedup was 8.99× for later boxes and 2.46× for all
three boxes together. The first box still requires encoding the photo.

[Per-prompt measurements](prompt_cache.csv) · [Summary and checkpoint hashes](prompt_cache.json)

## Check the recorded measurements

From the repository root, run the [analysis script](../../../distill/analyze_cpu.py)
with [uv](https://docs.astral.sh/uv/). It needs only NumPy and the two CSVs.

```bash
uv run --script distill/analyze_cpu.py
```

Speedup is the ratio of the two median latencies. We resample the same image
IDs for both methods 10,000 times, retaining all boxes for each sampled image.
The [95% intervals](paired.json) describe variation across images on this CPU.
They do not cover changes in hardware or system load.

## Run fresh timings

Use the [PyTorch CPU setup](../../../distill/experiment.md#run-fresh-predictions-on-cpu)
with both test datasets, the released L0 weights and the student checkpoint
from [training](../../../distill/README.md#run-the-main-experiment). Set `STUDY`
to the directory printed by that training run. These tests need access to
PyTorch layers and image features, so the standalone ONNX exports cannot
replace `model.pt` here.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python distill/benchmark_cpu.py \
  --student-weights "$STUDY/human500+sam3-s1/model.pt"
```

The [benchmark](../../../distill/benchmark_cpu.py) writes fresh CSVs and
summaries to a new `runs/cpu-bench-…/` directory. It warms up each model on
five images and excludes model loading, disk reads and image decoding. It
rotates the four encoder configurations and alternates the two feature reuse
strategies to balance execution order.

Compare timings within each test. The two tests and the [main inference
benchmark](../inference.csv) were timed separately. Their baselines differ,
and the speedups cannot be multiplied.
