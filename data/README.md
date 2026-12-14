# Datasets and checkpoints

The source checkout excludes datasets, weights and teacher outputs. The [frozen splits](../splits/) identify the
images used in each experiment. The [box prompts](../distill/boxes/) are
stored separately.

| Task | Setup |
|---|---|
| Recompute the main scores | Use the [recorded measurements](../results/) with the [saved-score instructions](../distill/experiment.md#recompute-the-comparison-from-saved-scores). No dataset downloads are needed. |
| Predict masks on test images | Run the [CPU experiment](../README.md#run-the-cpu-experiment) on 16 images from COD10K and NC4K. |
| Train and evaluate | Use [a Linux GPU](../distill/README.md#setup-without-orcd) or [ORCD](../orcd/README.md) for COD10K, NC4K and COCO. [Generating teacher labels](../analysis/pilot/README.md#generate-teacher-labels) requires access to SAM 3 weights. |

## Data sources

| Dataset | Use |
|---|---|
| [COD10K](https://github.com/DengPingFan/SINet) · [Parquet mirror](https://huggingface.co/datasets/nobg/COD10K) | Camouflaged objects. We use the training split for the pilot and student training, then evaluate on 2,026 test images. |
| [NC4K](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment) | A second camouflage dataset with 4,121 test images. |
| [COCO](https://cocodataset.org/) | Box and one-click prompts on everyday objects from the 2017 validation set. |
| [DIS5K and ThinObject-5K](https://huggingface.co/sam-hq-team/sam-hq-training) | Fine detail and thin structures in the initial comparisons. |
| [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | Reference performance on pet outlines. |

The [dataset downloader](../setup/download_data.py) lists the source files
and verifies their SHA-256 checksums. The poster and demo show selected
images with boxes and mask overlays. The [demo metadata](../demo/samples.json)
lists each example by dataset, image ID and prompt.

## Image credits

The figures and video compare model predictions for an academic project.
The source photographs remain credited to their creators. The repository
does not distribute the underlying datasets.

- The [COD10K authors](https://github.com/DengPingFan/SINet#9-license)
  specify noncommercial use. The [NC4K authors](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment#new-dataset-nc4k)
  provide the original test images and annotations.
- COCO 515266, the pickup truck, uses [Got Water Damage?](https://www.flickr.com/photos/niceimages/8150642174/)
  by drpavloff. The photo and annotated comparison are available under
  [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/).
- COCO 97278, the snowboard, uses [Snowboarding](https://www.flickr.com/photos/ontask/3161956651/)
  by OnTask (© Wisconsin DNR Winter Wonderland). The photo and annotated
  comparison are available under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).

The comparisons resize the photos and overlay prompts, human outlines
and predicted masks. The image licenses above apply to those examples.

## Models and dependencies

The [setup script](../setup/setup_vendor.py) pins the upstream revisions of
[EfficientViT-SAM](https://github.com/mit-han-lab/efficientvit),
[SAM 3](https://github.com/facebookresearch/sam3),
[SAM 2](https://github.com/facebookresearch/sam2) and
[HQ-SAM](https://github.com/SysCV/sam-hq). See the
[Python dependencies](../setup/requirements.txt) and
[checkpoint downloader](../setup/download_checkpoints.py) for versions and
weight checksums.
