"""Predict the top-ranked mask for a box prompt."""

import sys

import numpy as np
import torch

import common as C

STUDENT = C.ROOT / "runs/human500+sam3-s1/model.pt"
HUMAN = C.ROOT / "runs/human500-s1/model.pt"


class BoxModel:
    def __init__(self, name="l0", weights=None, device="cuda"):
        self.device = device
        if name == "sam3":
            sys.path.insert(0, str(C.ROOT / "analysis/pilot"))
            from sam3_compat import Sam3BoxPredictor, load_sam3

            self.model, processor, info = load_sam3(device, verify_checksum=True)
            self.predictor = Sam3BoxPredictor(self.model, processor)
            self.checkpoint = C.ROOT / info["checkpoint"]
            self.precision = "float32 weights, bfloat16 autocast"
        else:
            from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor

            self.model = C.load_l0(weights, device=device, name=name)
            self.predictor = EfficientViTSamPredictor(self.model)
            self.checkpoint = weights or C.CKPTS[name]
            self.precision = "float32"
        self.name = name

    @torch.inference_mode()
    def set_image(self, rgb):
        self.predictor.set_image(rgb)

    @torch.inference_mode()
    def predict(self, box):
        if self.name == "sam3":
            masks, scores, _ = self.predictor.predict(box, True)
        else:
            xyxy = self.predictor.apply_boxes(np.asarray(box, dtype=np.float64)[None])
            boxes = torch.as_tensor(xyxy, dtype=torch.float32, device=self.device)
            masks, scores, _ = self.predictor.predict_torch(None, None, boxes, None, True)
            masks, scores = masks[0], scores[0]
        return masks[scores.argmax()].cpu().numpy()
