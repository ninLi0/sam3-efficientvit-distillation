"""Convert COD10K Parquet shards to SINet-style Imgs/ and GT/ folders.

Pass a new output directory and the input shards. The converter uses the
stored filenames when possible and writes a manifest to the output directory.

Usage: python -I analysis/headroom/cod10k_from_hf_parquet.py OUT_DIR PARQUET [PARQUET ...]
"""
import hashlib, io, json, os, re, sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

SAFE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def kind(b: bytes) -> str:
    if b[:3] == b"\xff\xd8\xff":
        return "jpg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return "unknown"


def stem_from(path, fallback):
    if path:
        base = os.path.basename(str(path))
        stem, _ = os.path.splitext(base)
        if SAFE.match(base) and stem and ".." not in base:
            return stem, True
    return fallback, False


def main():
    out = Path(sys.argv[1])
    files = [Path(p) for p in sys.argv[2:]]
    if out.exists():
        sys.exit(f"{out} already exists; refusing to overwrite")
    (out / "Imgs").mkdir(parents=True)
    (out / "GT").mkdir()
    seen, records, idx = set(), [], 0
    stats = {"image_kinds": {}, "mask_kinds": {}, "named_from_path": 0, "index_named": 0,
             "mask_not_binary": 0, "size_mismatch": 0}
    for f in files:
        table = pq.read_table(f)
        if idx == 0:
            print("schema:", table.schema)
        cols = table.to_pydict()
        for img, msk in zip(cols["image"], cols["mask"]):
            ib, mb = img["bytes"], msk["bytes"]
            ik, mk = kind(ib), kind(mb)
            stats["image_kinds"][ik] = stats["image_kinds"].get(ik, 0) + 1
            stats["mask_kinds"][mk] = stats["mask_kinds"].get(mk, 0) + 1
            stem, named = stem_from(img.get("path"), f"COD10K-CAM-hf-{idx:05d}")
            mstem, _ = stem_from(msk.get("path"), stem)
            if named and not stem.startswith("COD10K-CAM-"):
                stem, named = f"COD10K-CAM-hf-{idx:05d}", False
            stats["named_from_path" if named else "index_named"] += 1
            if stem in seen:
                sys.exit(f"duplicate name {stem}")
            seen.add(stem)
            im = Image.open(io.BytesIO(ib)); m = Image.open(io.BytesIO(mb))
            if im.size != m.size:
                stats["size_mismatch"] += 1
            arr = np.asarray(m.convert("L"))
            frac_mid = float(((arr > 10) & (arr < 245)).mean())
            if frac_mid > 0.01:
                stats["mask_not_binary"] += 1
            (out / "Imgs" / f"{stem}.{ 'jpg' if ik == 'jpg' else ik}").write_bytes(ib)
            (out / "GT" / f"{stem}.png").write_bytes(mb if mk == "png" else _to_png(m))
            records.append({"name": stem, "image_path_in_parquet": img.get("path"),
                            "mask_path_in_parquet": msk.get("path"), "size": im.size,
                            "mask_stem_matches": mstem == stem,
                            "foreground_fraction": float((arr > 127).mean())})
            idx += 1
    # The split name comes from the Parquet file names (train-0000x-of-... or test-0000x-of-...).
    splits = sorted({f.name.split("-", 1)[0] for f in files})
    split = splits[0] if len(splits) == 1 else "+".join(splits)
    manifest = {
        "source": f"https://huggingface.co/datasets/nobg/COD10K ({split} split, Parquet)",
        "parquet_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "count": idx, "stats": stats, "records": records,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"count": idx, **stats}, indent=1))
    print("first names:", [r["name"] for r in records[:3]])
    print("mask stem matches image stem:", sum(r["mask_stem_matches"] for r in records), "/", idx)


def _to_png(m):
    buf = io.BytesIO(); m.save(buf, format="PNG"); return buf.getvalue()


if __name__ == "__main__":
    main()
