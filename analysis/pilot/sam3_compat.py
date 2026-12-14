"""Run SAM 3 interactive box prompts with the pinned upstream code.

Imports: supply compatibility stubs for missing packages needed to import
SAM 3. These also apply on CUDA when an optional dependency is absent.

Device placement: build on CPU, redirect hard-coded CUDA allocations when
CUDA is unavailable, and move cached tensors along with the model.

Hole filling: use OpenCV for 8-connected components when scikit-image is
absent. On CUDA without cc_torch or Triton, compute those components on CPU.
Treat skipped mask postprocessing as an error.

Precision: use bfloat16 autocast on every device. On CPU and MPS, reproduce
the CUDA fused MLP arithmetic with bfloat16 inputs, float32 accumulation,
and tanh-approximate GELU.

Set MPS fallback before importing torch so unsupported MPS ops can run on CPU.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # must precede the first torch import

import contextlib  # noqa: E402
import importlib.util  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SAM3_DIR = ROOT / "vendor/sam3"
SAM3_COMMIT = "31cb7e624e4fe95301b1be1d4e809111593d2e45"
CKPT = ROOT / "data/checkpoints/sam3/sam3.pt"
CKPT_SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"  # HF LFS sha256
BRIDGES = []  # which bridges were applied, recorded in every results file


def _install_import_bridges():
    if str(SAM3_DIR) not in sys.path:
        sys.path.insert(0, str(SAM3_DIR))
    try:
        import pkg_resources  # noqa: F401
    except ImportError:
        def resource_filename(package, rel):
            return os.path.join(os.path.dirname(importlib.util.find_spec(package).origin), rel)
        sys.modules["pkg_resources"] = types.SimpleNamespace(resource_filename=resource_filename)
        BRIDGES.append("pkg_resources stub (resource_filename only)")
    if importlib.util.find_spec("triton") is None and "sam3.model.edt" not in sys.modules:
        edt = types.ModuleType("sam3.model.edt")

        def edt_triton(*_, **__):
            raise RuntimeError("edt_triton needs Triton/CUDA; it is not part of the box-prompt path")
        edt.edt_triton = edt_triton
        sys.modules["sam3.model.edt"] = edt
        BRIDGES.append("sam3.model.edt stub (edt_triton raises if called; unused by predict_inst)")
    class _Missing(types.ModuleType):
        def __getattr__(self, attr):
            raise AttributeError(f"{self.__name__}.{attr}: not installed here (not used by the box-prompt path)")

    if importlib.util.find_spec("pycocotools") is None:
        # Imported only through the training-data collator (sam3_tracker_base -> sam3.train.data); its RLE helpers
        # are never called at inference. Any use raises.
        coco = types.ModuleType("pycocotools")
        coco.mask = _Missing("pycocotools.mask")
        sys.modules["pycocotools"], sys.modules["pycocotools.mask"] = coco, coco.mask
        BRIDGES.append("pycocotools stub (imported by the training-data collator; raises if used)")
    if importlib.util.find_spec("psutil") is None:
        # Imported at module level by the multi-GPU video predictor (model_builder imports it); unused for images.
        sys.modules["psutil"] = _Missing("psutil")
        BRIDGES.append("psutil stub (imported by the video predictor; raises if used)")


_install_import_bridges()
import sam3.perflib.connected_components as _cc  # noqa: E402
from sam3 import build_sam3_image_model  # noqa: E402
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402


def _cc_opencv_single(values: torch.Tensor):
    """Same contract as sam3.perflib.connected_components.connected_components_cpu_single:
    dense labels (0 = background) and, per pixel, the area of its component; 8-connected."""
    assert values.dim() == 2
    n, labels = cv2.connectedComponents((values.cpu().numpy() != 0).astype(np.uint8), connectivity=8)
    areas = np.bincount(labels.ravel(), minlength=n)
    areas[0] = 0
    return torch.from_numpy(labels.astype(np.int64)), torch.from_numpy(areas[labels].astype(np.int64))


if importlib.util.find_spec("skimage") is None:
    _cc.connected_components_cpu_single = _cc_opencv_single
    BRIDGES.append("connected components for hole filling: OpenCV 8-connected (scikit-image absent)")
if torch.cuda.is_available() and not _cc.HAS_CC_TORCH and importlib.util.find_spec("triton") is None:
    # Preserve hole filling when CUDA connected-component kernels are unavailable.
    _cc_gpu_default = _cc.connected_components

    def _cc_cuda_via_cpu(input_tensor):
        if not input_tensor.is_cuda:
            return _cc_gpu_default(input_tensor)
        x = input_tensor.unsqueeze(1) if input_tensor.dim() == 3 else input_tensor
        labels, counts = _cc.connected_components_cpu(x.cpu())
        return labels.to(x.device), counts.to(x.device)
    _cc.connected_components = _cc_cuda_via_cpu
    BRIDGES.append("connected components on CUDA without Triton/cc_torch: computed on CPU, 8-connected")
warnings.filterwarnings("error", message=r"(?s).*Skipping the post-processing step")

import sam3.model.vitdet as _vitdet  # noqa: E402
import torch.nn.functional as F  # noqa: E402

AUTOCAST_DTYPE = torch.bfloat16


def _addmm_act_cuda_semantics(activation, linear, mat1):
    """Apply the CUDA fused MLP arithmetic with portable PyTorch operations."""
    if torch.is_grad_enabled():
        raise ValueError("Expected grad to be disabled.")
    bf = torch.bfloat16
    w = linear.weight.detach().to(bf).float()
    b = linear.bias.detach().to(bf).float()
    x = mat1.to(bf).float()
    with torch.autocast(device_type=x.device.type, enabled=False):
        y = F.linear(x, w, b)  # products of bfloat16 values are exact in float32; float32 accumulation
        if activation in [torch.nn.functional.gelu, torch.nn.GELU]:
            y = F.gelu(y, approximate="tanh")
        elif activation in [torch.nn.functional.relu, torch.nn.ReLU]:
            y = F.relu(y)
        else:
            raise ValueError(f"Unexpected activation {activation}")
    return y.to(bf)


def use_portable_addmm_act():
    """Off CUDA, route the encoder MLP through _addmm_act_cuda_semantics (called by load_sam3)."""
    if _vitdet.addmm_act is not _addmm_act_cuda_semantics:
        _vitdet.addmm_act = _addmm_act_cuda_semantics
        BRIDGES.append("vitdet.addmm_act: bf16 inputs, float32 accumulate, tanh-GELU, one bf16 rounding (CUDA's "
                       "_addmm_activation semantics; the CPU kernel would use exact GELU, MPS has none)")


@contextlib.contextmanager
def _cuda_literals_to_cpu():
    """Redirect device='cuda' in torch.zeros/torch.arange to CPU while the model is built."""
    if torch.cuda.is_available():
        yield
        return
    orig = {name: getattr(torch, name) for name in ("zeros", "arange")}

    def wrap(fn):
        def inner(*a, **k):
            if str(k.get("device", "")).startswith("cuda"):
                k["device"] = "cpu"
            return fn(*a, **k)
        return inner
    for name, fn in orig.items():
        setattr(torch, name, wrap(fn))
    try:
        yield
    finally:
        for name, fn in orig.items():
            setattr(torch, name, fn)


def _to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_to_device(o, device) for o in obj)
    if isinstance(obj, list):
        return [_to_device(o, device) for o in obj]
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj


def _has_tensor(obj):
    if isinstance(obj, torch.Tensor):
        return True
    if isinstance(obj, (tuple, list)):
        return any(_has_tensor(o) for o in obj)
    if isinstance(obj, dict):
        return any(_has_tensor(v) for v in obj.values())
    return False


def _move_plain_tensor_attributes(model, device):
    """model.to() moves parameters and buffers only; move the other cached tensors too."""
    moved = []
    for mod_name, mod in model.named_modules():
        if isinstance(mod, torch.jit.ScriptModule):  # compiled modules keep their state in C++; model.to() handles it
            continue
        registered = set(mod._parameters) | set(mod._buffers) | set(mod._modules)
        for attr, val in list(vars(mod).items()):
            if attr.startswith("_") or attr in registered or not _has_tensor(val):
                continue
            setattr(mod, attr, _to_device(val, device))
            moved.append(f"{mod_name}.{attr}")
    return moved


def load_sam3(device, verify_checksum=False):
    """Build SAM 3 with the interactive (SAM 1 task) head from the local checkpoint, float32."""
    if not CKPT.exists():
        raise SystemExit(f"missing {CKPT}")
    if verify_checksum:
        import hashlib
        with CKPT.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != CKPT_SHA256:
            raise SystemExit(f"{CKPT} sha256 {digest} != {CKPT_SHA256}")
    commit = subprocess.check_output(["git", "-C", str(SAM3_DIR), "rev-parse", "HEAD"], text=True).strip()
    if commit != SAM3_COMMIT:
        raise SystemExit(f"vendor/sam3 is at {commit}, expected {SAM3_COMMIT}")
    dirty = subprocess.check_output(["git", "-C", str(SAM3_DIR), "status", "--porcelain", "--untracked-files=no"],
                                    text=True).strip()
    if dirty:
        raise SystemExit(f"vendor/sam3 has local changes:\n{dirty}")
    if not str(device).startswith("cuda"):
        use_portable_addmm_act()
    bpe = SAM3_DIR / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"
    with _cuda_literals_to_cpu():
        model = build_sam3_image_model(bpe_path=str(bpe), device="cpu", checkpoint_path=str(CKPT),
                                       load_from_HF=False, enable_inst_interactivity=True)
    model = model.to(device).eval()
    moved = _move_plain_tensor_attributes(model, device) if device != "cpu" else []
    processor = Sam3Processor(model, device=device)
    info = {"sam3_commit": commit, "checkpoint": str(CKPT.relative_to(ROOT)), "checkpoint_sha256_expected": CKPT_SHA256,
            "device": device, "torch": torch.__version__,
            "precision": "float32 weights, torch.autocast(bfloat16) around set_image and every prediction (as Meta's "
                         "notebooks on CUDA); encoder MLP fc1 always bfloat16 (SAM 3's fused addmm_act)",
            "PYTORCH_ENABLE_MPS_FALLBACK": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
            "bridges": list(BRIDGES), "moved_tensor_attributes": len(moved),
            "parameters_total_M": sum(p.numel() for p in model.parameters()) / 1e6}
    return model, processor, info


class Sam3BoxPredictor:
    """set_image once per image, then any number of boxes. Mirrors Sam3Image.predict_inst exactly
    (same feature preparation and the interactive predictor's own _prep_prompts/_predict), but keeps
    masks on the device instead of copying them to NumPy for every box."""

    def __init__(self, model, processor):
        self.model, self.processor = model, processor
        self.inst = model.inst_interactive_predictor
        self.device_type = next(model.parameters()).device.type

    def autocast(self):
        return torch.autocast(device_type=self.device_type, dtype=AUTOCAST_DTYPE)

    @torch.inference_mode()
    def set_image(self, image_rgb):
        with self.autocast():
            self._set_image(image_rgb)

    def _set_image(self, image_rgb):
        from PIL import Image
        state = self.processor.set_image(Image.fromarray(image_rgb))  # PIL: (width, height) read correctly
        orig_hw = (state["original_height"], state["original_width"])
        assert orig_hw == image_rgb.shape[:2], (orig_hw, image_rgb.shape)
        inst = self.inst
        backbone_out = state["backbone_out"]["sam2_backbone_out"]
        _, vision_feats, _, _ = inst.model._prepare_backbone_features(backbone_out)
        vision_feats[-1] = vision_feats[-1] + inst.model.no_mem_embed
        feats = [feat.permute(1, 2, 0).view(1, -1, *size)
                 for feat, size in zip(vision_feats[::-1], inst._bb_feat_sizes[::-1])][::-1]
        inst._features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
        inst._is_image_set = True
        inst._orig_hw = [orig_hw]
        self.state = state

    @torch.inference_mode()
    def predict(self, box_xyxy, multimask, return_logits=False):
        """Returns (masks [C,H,W] bool on device (or float logits), quality [C], low-res logits [C,288,288])."""
        with self.autocast():
            _, _, _, unnorm_box = self.inst._prep_prompts(None, None, np.asarray(box_xyxy, dtype=np.float32)[None, :],
                                                          None, True)
            masks, quality, low = self.inst._predict(None, None, unnorm_box, None, multimask_output=multimask,
                                                     return_logits=return_logits)
        return masks[0], quality[0].float(), low[0].float()

    @torch.inference_mode()
    def predict_inst_reference(self, image_rgb, box_xyxy, multimask):
        """The official path, for equivalence checks: processor.set_image + model.predict_inst (NumPy outputs)."""
        from PIL import Image
        with self.autocast():
            state = self.processor.set_image(Image.fromarray(image_rgb))
            return self.model.predict_inst(state, point_coords=None, point_labels=None,
                                           box=np.asarray(box_xyxy, dtype=np.float32)[None, :],
                                           multimask_output=multimask)

    def clear(self):
        self.inst._features = None
        self.inst._is_image_set = False
        self.state = None
