"""Download released model weights and verify their SHA-256 hashes.

For SAM 3, request access at https://huggingface.co/facebook/sam3 and run
hf auth login in the project environment.

Usage: python setup/download_checkpoints.py  # L0 and SAM 3
       python setup/download_checkpoints.py --only l0,l1,l2,xl1
       python setup/download_checkpoints.py --verify-only
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPTS = {
    "l0": {"dest": "data/checkpoints/efficientvit_sam_l0.pt", "bytes": 139410184,
           "sha256": "c4f994b01a16d48bcf2fbbb089448cfbf58fae5811edfa8113c953b8b8cc64b8",
           "hf": ("mit-han-lab/efficientvit-sam", "efficientvit_sam_l0.pt", "a2f0c5929196a13ef1ffc9338d3f9e482e1e0e68")},
    "l1": {"dest": "data/checkpoints/efficientvit_sam_l1.pt", "bytes": 190916834,
           "sha256": "fa151df2b9b96896accd505470755cdd293a4c50cdabac95478f3fbd86d9152b",
           "hf": ("mit-han-lab/efficientvit-sam", "efficientvit_sam_l1.pt", "a2f0c5929196a13ef1ffc9338d3f9e482e1e0e68")},
    "l2": {"dest": "data/checkpoints/efficientvit_sam_l2.pt", "bytes": 245724244,
           "sha256": "d4bfd842224cbb99de09acc3325e81ac5b7e8725c8fbdab152305e5d934bfe4a",
           "hf": ("mit-han-lab/efficientvit-sam", "efficientvit_sam_l2.pt", "a2f0c5929196a13ef1ffc9338d3f9e482e1e0e68")},
    "xl1": {"dest": "data/checkpoints/efficientvit_sam_xl1.pt", "bytes": 814022923,
            "sha256": "10f42277679427c1183dcff19758e536aa86bcc4304e4b387ff48865784be05c",
            "hf": ("mit-han-lab/efficientvit-sam", "efficientvit_sam_xl1.pt", "a2f0c5929196a13ef1ffc9338d3f9e482e1e0e68")},
    "sam3": {"dest": "data/checkpoints/sam3/sam3.pt", "bytes": 3450062241,
             "sha256": "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e",
             "hf": ("facebook/sam3", "sam3.pt", "3c879f39826c281e95690f02c7821c4de09afae7")},
    "sam21": {"dest": "data/checkpoints/sam2.1_hiera_large.pt", "bytes": 898083611,
              "sha256": "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
              "url": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"},
    "hqsam": {"dest": "data/checkpoints/sam_hq_vit_l.pth", "bytes": 1254865805,
              "sha256": "e1a6c385d62bf005ded91a54d5ec55c985cfc4103ef89c08d90f39f04934c343",
              "hf": ("lkeab/hq-sam", "sam_hq_vit_l.pth", None)},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(spec, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if "hf" in spec:
        from huggingface_hub import hf_hub_download
        repo, fn, rev = spec["hf"]
        got = Path(hf_hub_download(repo, fn, revision=rev, local_dir=str(dest.parent)))
        if got.resolve() != dest.resolve():
            shutil.move(str(got), str(dest))
    else:
        tmp = dest.with_suffix(dest.suffix + ".partial")
        with urllib.request.urlopen(spec["url"]) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 24)
        tmp.replace(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="l0,sam3", help=f"comma-separated from {','.join(CKPTS)}")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    ok = True
    for key in args.only.split(","):
        spec = CKPTS[key]
        dest = ROOT / spec["dest"]
        if not dest.exists():
            if args.verify_only:
                print(f"MISSING  {spec['dest']}")
                ok = False
                continue
            print(f"downloading {key} -> {spec['dest']} ({spec['bytes'] / 1e9:.2f} GB)", flush=True)
            fetch(spec, dest)
        size, digest = dest.stat().st_size, sha256(dest)
        good = size == spec["bytes"] and digest == spec["sha256"]
        ok &= good
        print(f"{'ok' if good else 'BAD':8s} {spec['dest']} ({size} bytes, sha256 {digest[:16]}...)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
