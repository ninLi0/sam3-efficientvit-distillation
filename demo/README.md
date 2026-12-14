# Segmentation demo

Compare released EfficientViT-SAM-L0 with the same model fine-tuned for
camouflage using SAM 3 masks. The photo and box are shared by both models.

[Watch the 37-second demo](segmentation-demo.mp4) to see a box drawn by
hand, two camouflage successes and one failure. The recording has on-screen
captions and ends with the test-set averages.

## Saved comparisons

Extract the repository ZIP and open `demo/saved.html` in a browser. Expand
an example to see the box, human outline, and both saved predictions. The
page works offline and includes camouflage gains and partial misses.

![Saved katydid comparison](figures/camouflage-4027.jpg)

These are selected examples from the seed-1 student. [The final poster](../poster/poster.pdf)
reports the test-set averages.

## Live CPU demo

Use the project's Python environment with PyTorch and torchvision. Install
[the project dependencies](../setup/requirements.txt) and set up the pinned
upstream code and released L0 weights from the repository root.

```bash
python -m pip install -r setup/requirements.txt
python setup/setup_vendor.py
python setup/download_checkpoints.py --only l0
```

Use the seed-1 checkpoint from the [main training run](../distill/README.md#run-the-main-experiment).
It is saved under `runs/main-…/human500+sam3-s1/model.pt`. Start the local
server with the path to that file.

```bash
python demo/serve.py --weights /path/to/model.pt
```

Open [the live demo](http://127.0.0.1:8765/present). Use **Upload image** and
draw a box. Releasing the box runs both models. Each mask shows the time for
one CPU inference, including image encoding and mask prediction.

### Optional sample images

To enable the built-in sample picker, set up the public test datasets and
prepare the selected images on your machine.

```bash
python setup/download_data.py --only cod10k-test,nc4k
python demo/prepare_samples.py
```

Add `coco` to the download list for the two everyday-object samples.
The sample builder skips datasets you do not have. Run it again after adding
data. **Compare both models** uses the preloaded box. Target IoU measures
overlap with the annotated mask for that sample. Live timings depend on your hardware.

The gallery uses JPEG copies of the photos. The truck example was saved twice
at JPEG quality 94. The sample builder repeats that step to match the recorded
comparison. The [benchmark](../distill/experiment.md) uses the original test
images. Scores for individual photos can vary slightly with image encoding.
