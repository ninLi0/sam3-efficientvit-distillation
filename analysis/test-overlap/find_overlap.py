"""Find test images with copies or same-scene shots in COD10K training.

Compare 64×64 grayscale thumbnails, including mirrored test images.
Record pairs at correlation ≥ 0.95 automatically. Review each remaining
image's strongest match by eye when the correlation is between 0.80 and
0.95. Exclude automatic matches and reviewed same-scene pairs from the
deduplicated test set. Matches below the threshold can be missed.

Usage: .venv/bin/python analysis/test-overlap/find_overlap.py --test cod10k-test
       .venv/bin/python analysis/test-overlap/find_overlap.py --test nc4k
Use --sheet to draw unreviewed pairs and --dry-run to preview the counts.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN = ROOT / "data/cod10k/TrainDataset"
TESTS = {"cod10k-test": (ROOT / "data/cod10k/TestDataset", "Imgs", "GT", "COD10K-CAM-*.jpg"),
         "nc4k": (ROOT / "data/nc4k/NC4K", "Imgs", "GT", "*.jpg")}
AUTO, BORDER = 0.95, 0.80
Image.MAX_IMAGE_PIXELS = None


def features(path):
    g = Image.open(path).convert("L")
    d = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    dhash = np.packbits((d[:, 1:] > d[:, :-1]).ravel()).view(">u8")[0]
    t = np.asarray(g.resize((64, 64), Image.BILINEAR), dtype=np.float32)
    z = lambda a: ((a - a.mean()) / (a.std() + 1e-6)).ravel()  # noqa: E731
    return dhash, z(t), z(t[:, ::-1])


def load(folder, sub, pattern):
    names = sorted(p.stem for p in (folder / sub).glob(pattern))
    h, t, tm = zip(*(features(folder / sub / f"{n}{Path(pattern).suffix}") for n in names))
    return names, np.array(h, dtype=np.uint64), np.stack(t), np.stack(tm)


def mask_iou(a, b):
    ma = np.asarray(Image.open(a).convert("L")) > 127
    mb = Image.open(b).convert("L")
    if mb.size != (ma.shape[1], ma.shape[0]):
        mb = mb.resize((ma.shape[1], ma.shape[0]), Image.NEAREST)
    mb = np.asarray(mb) > 127
    u = (ma | mb).sum()
    return round(float((ma & mb).sum() / u), 4) if u else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, choices=list(TESTS))
    ap.add_argument("--sheet", type=Path, help="draw the borderline pairs side by side into this PNG")
    ap.add_argument("--border", type=float, default=BORDER, help=f"lower end of the borderline band (default {BORDER})")
    ap.add_argument("--dry-run", action="store_true", help="print counts only; don't write the JSON")
    args = ap.parse_args()
    folder, isub, gsub, pattern = TESTS[args.test]
    split = json.loads((ROOT / "splits/cod10k-train-split.json").read_text())
    part = {n: k for k in ("pilot", "human", "box_only") for n in split[k]}
    part.update({e["id"]: "excluded" for e in split["excluded"]})

    trn, trh, trt, _ = load(TRAIN, "Imgs", "COD10K-CAM-*.jpg")
    ten, teh, tet, tem = load(folder, isub, pattern)
    corr = np.maximum(tet @ trt.T, tem @ trt.T) / trt.shape[1]
    ham = np.unpackbits(np.bitwise_xor(teh[:, None], trh[None, :]).view(np.uint8).reshape(len(ten), len(trn), 8), axis=2).sum(2)
    best_j, best = corr.argmax(1), corr.max(1)
    verdicts = json.loads((HERE / "manual-verdicts.json").read_text()).get(args.test, {})

    def row(i, j):
        a, b = folder / isub / f"{ten[i]}{Path(pattern).suffix}", TRAIN / "Imgs" / f"{trn[j]}.jpg"
        return {"test": ten[i], "train": trn[j], "train_split_part": part.get(trn[j], "not in split"),
                "thumb_corr": round(float(corr[i, j]), 4), "dhash_distance": int(ham[i, j]),
                "byte_identical": a.read_bytes() == b.read_bytes(),
                "mask_iou": mask_iou(folder / gsub / f"{ten[i]}.png", TRAIN / "GT" / f"{trn[j]}.png")}

    auto = [row(i, j) for i, j in sorted(set(map(tuple, np.argwhere(corr >= AUTO))) |
                                        {(i, j) for i, j in np.argwhere(ham <= 10) if corr[i, j] >= AUTO})]
    auto_ids = {r["test"] for r in auto}
    border = [row(i, best_j[i]) for i in np.argsort(-best) if args.border < best[i] < AUTO and ten[i] not in auto_ids]
    for r in border:
        r["verdict"] = verdicts.get(r["test"], {}).get("verdict", "NOT REVIEWED")
        r["verdict_note"] = verdicts.get(r["test"], {}).get("note", "")
    unreviewed = [r["test"] for r in border if r["verdict"] == "NOT REVIEWED"]
    same_scene = [r for r in border if r["verdict"] == "same scene"]
    excluded = sorted(auto_ids | {r["test"] for r in same_scene})
    out = {"test_set": args.test, "n_test": len(ten), "n_train_compared": len(trn),
           "rule": f"automatic pair: 64x64 grayscale correlation >= {AUTO} (also mirrored); borderline: best correlation in "
                   f"({args.border}, {AUTO}), judged by eye in manual-verdicts.json; the deduplicated test set leaves out "
                   "automatic pairs and 'same scene' verdicts",
           "automatic_pairs": auto, "borderline_pairs": border, "unreviewed_borderline": unreviewed,
           "excluded_from_deduplicated_set": excluded, "n_deduplicated": len(ten) - len(excluded),
           "train_split_parts_of_excluded": {k: sum(1 for r in auto + same_scene if r["train_split_part"] == k)
                                             for k in ("pilot", "human", "box_only", "excluded", "not in split")}}
    if not args.dry_run:
        (HERE / f"overlap-{args.test}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("automatic_pairs", "borderline_pairs")}, indent=1))
    print(f"automatic pairs: {len(auto)}; borderline: {len(border)} (unreviewed {len(unreviewed)}); "
          f"deduplicated set: {out['n_deduplicated']} of {len(ten)}")

    todo = [r for r in border if r["verdict"] == "NOT REVIEWED"]
    if args.sheet and todo:  # unreviewed pairs only, 10 per image: <sheet>-1.png, <sheet>-2.png, ...
        from PIL import ImageDraw
        W, H = 260, 195
        args.sheet.parent.mkdir(parents=True, exist_ok=True)
        for s in range(0, len(todo), 10):
            chunk = todo[s:s + 10]
            sheet = Image.new("RGB", (2 * W + 10, len(chunk) * (H + 22)), "white")
            dr = ImageDraw.Draw(sheet)
            for k, r in enumerate(chunk):
                y = k * (H + 22)
                for c, (p, label) in enumerate(((folder / isub / f"{r['test']}{Path(pattern).suffix}", f"TEST {r['test'][-28:]}"),
                                                (TRAIN / "Imgs" / f"{r['train']}.jpg", f"TRAIN {r['train'][11:]} r={r['thumb_corr']}"))):
                    im = Image.open(p).convert("RGB"); im.thumbnail((W, H))
                    sheet.paste(im, (c * (W + 10), y + 20)); dr.text((c * (W + 10), y + 4), label, fill="black")
            path = args.sheet.with_name(f"{args.sheet.stem}-{s // 10 + 1}.png")
            sheet.save(path)
            print("sheet:", path, [r["test"] for r in chunk])


if __name__ == "__main__":
    main()
