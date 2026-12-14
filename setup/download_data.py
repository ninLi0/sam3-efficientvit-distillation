"""Download, verify, and prepare datasets in data/.

SETS lists source files and checksums. See data/README.md for dataset details.
Options: cod10k (default, training), cod10k-test, nc4k, coco (val2017),
dis5k (DIS-TR and DIS-VD), thin (COIFT, HRSOD, ThinObject-5K), and pets.

Usage: python setup/download_data.py --only cod10k,cod10k-test,nc4k,coco
       python setup/download_data.py --verify-only --only cod10k,cod10k-test
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COD_REPO, COD_REV = "nobg/COD10K", "79e69ec4dac9db0b633c1ce832b6dbcaa1b2b532"
HQ = "https://huggingface.co/sam-hq-team/sam-hq-training/resolve/main/data"
SETS = {
    "cod10k": {"files": [
        {"hf": f"data/train-0000{i}-of-00002.parquet", "dest": f"data/cod10k/hf-mirror/train-0000{i}-of-00002.parquet",
         "bytes": b, "sha256": s} for i, b, s in [
            (0, 491893290, "74000b7e7424ee8c7e49d48df7b68c0a881a344904382fb99aeed90ced331887"),
            (1, 454085302, "f04884160230afad5848731638c860178fcc17227a39edf0073378a635ec36d6")]],
        "convert_to": "data/cod10k/TrainDataset", "expected": 3040},
    "cod10k-test": {"files": [
        {"hf": f"data/test-0000{i}-of-00002.parquet", "dest": f"data/cod10k/hf-mirror-test/test-0000{i}-of-00002.parquet",
         "bytes": b, "sha256": s} for i, b, s in [
            (0, 326464102, "819e61b9528871fcb23a6704e58da816936d5261d6873fe11563de7d4fb00140"),
            (1, 296552742, "766acad0b8d6b3211cb14e62e5eb4fe4f277d20203e3e385793062a974ebc3e0")]],
        "convert_to": "data/cod10k/TestDataset", "expected": 2026},
    "dis5k": {"files": [{"url": f"{HQ}/DIS5K.zip", "dest": "data/hqseg/downloads/DIS5K.zip", "bytes": 3529707387,
                         "sha256": "881e4668606548c4ed4e3cf429d65962ae5c7710d97d99759889b2ebd95a03f0"}],
              "unzip_to": "data/hqseg", "creates": "data/hqseg/DIS5K"},
    "thin": {"files": [{"url": f"{HQ}/thin_object_detection.zip", "dest": "data/hqseg/downloads/thin_object_detection.zip",
                        "bytes": 2445237905,
                        "sha256": "133b9916eee3b9a38d87c8cbdc556962d42c36ec9e9fe9bb42b2ceebbe7200d2"}],
             "unzip_to": "data/hqseg/thin_object_detection", "creates": "data/hqseg/thin_object_detection/COIFT"},
    "pets": {"files": [
        {"url": "https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz", "dest": "data/oxford-iiit-pet/downloads/images.tar.gz",
         "bytes": 791918971, "sha256": "67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d"},
        {"url": "https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz",
         "dest": "data/oxford-iiit-pet/downloads/annotations.tar.gz", "bytes": 19173078,
         "sha256": "52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91"}],
        "untar_to": "data/oxford-iiit-pet", "creates": "data/oxford-iiit-pet/images"},
    "nc4k": {"files": [{"url": "https://drive.usercontent.google.com/download?id=1kzpX_U3gbgO9MuwZIWTuRVpiB7V6yrAQ"
                               "&export=download&confirm=t",
                        "dest": "data/nc4k/downloads/NC4K.zip", "bytes": 600648391,
                        "sha256": "1e9c446fade4647c38952b496eed355686b90c408bbf17474368b1d8b4fd5695"}],
             "unzip_to": "data/nc4k/NC4K", "creates": "data/nc4k/NC4K/Imgs"},
    "coco": {"files": [
        {"url": "http://images.cocodataset.org/zips/val2017.zip", "dest": "data/coco/downloads/val2017.zip",
         "bytes": 815585330, "sha256": "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"},
        {"url": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
         "dest": "data/coco/downloads/annotations_trainval2017.zip", "bytes": 252907541,
         "sha256": "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"}],
             "unzip_to": "data/coco", "creates": "data/coco/val2017"},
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
        got = Path(hf_hub_download(COD_REPO, spec["hf"], repo_type="dataset", revision=COD_REV,
                                   local_dir=str(ROOT / "tmp-download")))
        shutil.move(str(got), str(dest))
    else:
        tmp = dest.with_suffix(dest.suffix + ".partial")
        with urllib.request.urlopen(spec["url"]) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 24)
        tmp.replace(dest)


def safe_members(names, base):
    base = base.resolve()
    for n in names:
        target = (base / n).resolve()
        if not target.is_relative_to(base):
            raise SystemExit(f"archive member escapes {base}: {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="cod10k", help=f"comma-separated from {','.join(SETS)}")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    ok = True
    for key in args.only.split(","):
        cfg = SETS[key]
        for spec in cfg["files"]:
            dest = ROOT / spec["dest"]
            if not dest.exists():
                if args.verify_only:
                    print(f"MISSING  {spec['dest']}")
                    ok = False
                    continue
                print(f"downloading {spec['dest']} ({spec['bytes'] / 1e9:.2f} GB)", flush=True)
                fetch(spec, dest)
            size, digest = dest.stat().st_size, sha256(dest)
            good = size == spec["bytes"] and digest == spec["sha256"]
            ok &= good
            print(f"{'ok' if good else 'BAD':8s} {spec['dest']} (sha256 {digest[:16]}...)", flush=True)
            if not good:
                sys.exit(f"{dest} does not match the recorded hash; not unpacking it")
        if args.verify_only:
            continue
        if "convert_to" in cfg:
            out = ROOT / cfg["convert_to"]
            if out.exists():
                print(f"exists   {cfg['convert_to']} (not reconverted)")
            else:
                parquets = [str(ROOT / s["dest"]) for s in cfg["files"]]
                subprocess.run([sys.executable, "-I", str(ROOT / "analysis/headroom/cod10k_from_hf_parquet.py"),
                                str(out), *parquets], check=True)
            n = len(list((out / "Imgs").glob("COD10K-CAM-*.jpg")))
            print(f"{'ok' if n == cfg['expected'] else 'CHECK':8s} {cfg['convert_to']}: {n} COD10K-CAM images "
                  f"(expected {cfg['expected']})")
            ok &= n == cfg["expected"]
        elif not (ROOT / cfg["creates"]).exists():
            for spec in cfg["files"]:
                arc, to = ROOT / spec["dest"], ROOT / cfg.get("unzip_to", cfg.get("untar_to"))
                to.mkdir(parents=True, exist_ok=True)
                print(f"unpacking {spec['dest']} -> {to.relative_to(ROOT)}", flush=True)
                if arc.suffix == ".zip":
                    with zipfile.ZipFile(arc) as z:
                        safe_members(z.namelist(), to)
                        z.extractall(to)
                else:
                    with tarfile.open(arc) as t:
                        safe_members(t.getnames(), to)
                        t.extractall(to, filter="data")
        else:
            print(f"exists   {cfg['creates']} (not unpacked again)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
