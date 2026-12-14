"""Fetch the fixed CPU sample and reproduce EfficientViT-SAM-L0 preprocessing."""
import hashlib
from http.client import HTTPException
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import Request, urlopen

import numpy as np

MODELS = "https://github.com/ninLi0/sam3-efficientvit-distillation/releases/download/cpu-v1"
DATA = ("https://huggingface.co/datasets/cod-tdq/cod/resolve/"
        "c4e97371fa835cd0a778ba67c071f24ca5deaf11/Dataset/TestDataset")
SUBSETS = {"cod10k-test": "COD10K", "nc4k": "NC4K"}


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest, sha256):
    """Only cache complete downloads that match the pinned file."""
    if dest.is_file() and fingerprint(dest) == sha256:
        return dest
    dest.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(3):
        partial = None
        try:
            with urlopen(Request(url, headers={"User-Agent": "TinyML-CPU/1.0"}), timeout=90) as response:
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
                    partial = Path(f.name)
                    shutil.copyfileobj(response, f, length=1 << 20)
            if fingerprint(partial) != sha256:
                raise OSError("SHA-256 mismatch")
            partial.replace(dest)
            return dest
        except (OSError, HTTPException) as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not verify {url} ({exc}). Check your connection and retry.") from exc
            time.sleep(2 ** attempt)
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)


def sample_files(folder, samples):
    def pair(sample):
        name, key = sample["dataset"], sample["image_id"]
        base = f"{DATA}/{SUBSETS[name]}"
        photo = fetch(f"{base}/Imgs/{key}.jpg", folder / name / f"{key}.jpg", sample["photo_sha256"])
        mask = fetch(f"{base}/GT/{key}.png", folder / name / f"{key}.png", sample["mask_sha256"])
        return photo, mask

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(pair, samples))


def preprocess(photo, mask, box):
    from PIL import Image

    with Image.open(mask) as src:
        target = np.asarray(src.convert("L")) > 127
    with Image.open(photo) as src:
        w, h = src.size
        if target.shape != (h, w) or not target.any():
            raise ValueError(f"Invalid mask for {photo.name}")

        def resize(long_side):
            scale = long_side / max(h, w)
            return int(w * scale + .5), int(h * scale + .5)

        # L0 processes a 512-pixel image but encodes prompts in SAM's 1024-pixel frame.
        rw, rh = resize(512)
        rgb = src.convert("RGB").resize((rw, rh), Image.Resampling.BILINEAR)
    mean = np.array([.485, .456, .406], np.float32)
    std = np.array([.229, .224, .225], np.float32)
    pixels = (np.asarray(rgb, np.float32) / 255 - mean) / std
    image = np.zeros((1, 3, 512, 512), np.float32)
    image[0, :, :rh, :rw] = pixels.transpose(2, 0, 1)
    pw, ph = resize(1024)
    prompt = (np.array([box]) * [pw / w, ph / h, pw / w, ph / h]).astype(np.float32)
    return {"image": image, "box": prompt, "size": np.array([ph, pw, h, w], np.int64)}, target
