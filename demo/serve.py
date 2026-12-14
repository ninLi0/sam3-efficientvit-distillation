"""Serve the gallery and compare released and trained L0 on CPU."""

import argparse
import base64
import binascii
import io
import json
import math
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.parse import unquote, urlsplit

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "distill"))
from box_inference import STUDENT, BoxModel  # noqa: E402

MAX_BODY = 15 * 1024 * 1024
MAX_PIXELS = 4_000_000


def decode_request(body):
    data = json.loads(body)
    if not isinstance(data, dict) or not isinstance(data.get("image"), str):
        raise ValueError("Select an image first.")
    box = data.get("box")
    if not isinstance(box, list) or len(box) != 4 or any(
        not isinstance(v, (int, float)) or not math.isfinite(v) for v in box
    ):
        raise ValueError("Draw a box with four finite coordinates.")
    raw = base64.b64decode(data["image"], validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        w, h = image.size
        if w * h > MAX_PIXELS:
            raise ValueError("Use an image under four million pixels.")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError("Draw a box inside the image.")
        return np.array(image.convert("RGB")), box


class DemoServer(ThreadingHTTPServer):
    def __init__(self, address, model, gallery, original=None):
        self.model = model
        self.original = original
        self.gallery = gallery.resolve()
        self.predict_lock = Lock()
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    def respond(self, body, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def json_response(self, data, status=200):
        self.respond(json.dumps(data).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        route = unquote(urlsplit(self.path).path)
        if route in ("/", "/present"):
            self.respond((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif route == "/health":
            self.json_response({"compare": self.server.original is not None, "live_stats": True})
        elif route == "/saved.html":
            self.respond((HERE / "saved.html").read_bytes(), "text/html; charset=utf-8")
        elif route.startswith("/figures/"):
            filename = route.removeprefix("/figures/")
            folder = (HERE / "figures").resolve()
            path = (folder / filename).resolve()
            if path.is_relative_to(folder) and path.suffix == ".jpg" and path.is_file():
                self.respond(path.read_bytes(), "image/jpeg")
            else:
                self.send_error(404)
        elif route == "/examples":
            path = self.server.gallery / "gallery.json"
            if path.is_file():
                self.respond(path.read_bytes(), "application/json; charset=utf-8")
            else:
                self.json_response({"images": []})
        elif route.startswith("/examples/"):
            path = (self.server.gallery / route.removeprefix("/examples/")).resolve()
            types = {".jpg": "image/jpeg", ".png": "image/png"}
            if path.is_relative_to(self.server.gallery) and path.suffix in types and path.is_file():
                self.respond(path.read_bytes(), types[path.suffix])
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        route = urlsplit(self.path).path
        if route not in ("/predict", "/compare"):
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= MAX_BODY:
                self.json_response({"error": "The uploaded image is too large or missing."}, 413)
                return
            rgb, box = decode_request(self.rfile.read(n))
        except (ValueError, OSError, binascii.Error, UnidentifiedImageError, Image.DecompressionBombError):
            self.json_response({"error": "Use a valid image and draw a box inside it."}, 400)
            return
        if route == "/compare" and self.server.original is None:
            self.json_response({"error": "Released L0 is unavailable."}, 503)
            return
        with self.server.predict_lock:
            trained, trained_ms = predict_mask(self.server.model, rgb, box)
            if route == "/compare":
                original, original_ms = predict_mask(self.server.original, rgb, box)

        if route == "/compare":
            self.json_response({
                "released": original,
                "trained": trained,
                "timing_ms": {"released": original_ms, "trained": trained_ms},
            })
        else:
            self.json_response({"mask": trained})


def predict_mask(model, rgb, box):
    start = perf_counter()
    model.set_image(rgb)
    mask = model.predict(box)
    milliseconds = (perf_counter() - start) * 1000
    buffer = io.BytesIO()
    Image.fromarray(mask).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode(), milliseconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=STUDENT)
    parser.add_argument("--gallery", type=Path, default=ROOT / "runs/poster-demo-examples")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = BoxModel(weights=args.weights, device="cpu")
    original = BoxModel(device="cpu")
    with DemoServer(("127.0.0.1", args.port), model, args.gallery, original) as server:
        print(f"Demo ready at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
