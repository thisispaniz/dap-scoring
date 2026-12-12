"""Synthetic stick-figure corpus for a SMOKE TEST of the whole pipeline.
It checks that the code runs end to end; its numbers mean nothing.

Usage: python tests/make_synthetic.py --out synthetic --n 60 --size 512
Creates synthetic/raw/<group>/*.png, synthetic/annotations/{boxes_coco.json,
checklist_rater1.csv, checklist_rater2.csv} and synthetic/config.yaml.
"""
import argparse, json, random, sys
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.aggregate import mask_dependencies
from dapscore.rules import score_geometry
from dapscore.schema import ALL_CRITERIA, DETECTOR_CLASSES, TIER_C

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="synthetic")
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--size", type=int, default=512)
args = ap.parse_args()
rng = random.Random(1)
S = args.size
root = Path(args.out)


def figure(level):
    """Draw one figure; `level` 0-7 controls how many parts appear."""
    im = Image.new("L", (S, S), 255)
    d = ImageDraw.Draw(im)
    B = []
    lw = rng.choice([2, 3, 4])
    p = lambda base: rng.random() < base + 0.08 * level
    cx = S / 2 + rng.uniform(-30, 30)
    hr = rng.uniform(0.07, 0.11) * S
    hy = rng.uniform(0.06, 0.1) * S + hr
    head = [cx - hr, hy - hr, cx + hr, hy + hr]
    d.ellipse(head, outline=0, width=lw); B.append(("head", head))
    neck_h = rng.uniform(0.02, 0.05) * S if p(0.2) else 0
    if neck_h:
        nk = [cx - hr * .25, head[3], cx + hr * .25, head[3] + neck_h]
        d.rectangle(nk, outline=0, width=lw); B.append(("neck", nk))
    tw, th = rng.uniform(0.12, 0.2) * S, rng.uniform(0.15, 0.24) * S
    trunk = [cx - tw / 2, head[3] + neck_h, cx + tw / 2, head[3] + neck_h + th]
    d.rectangle(trunk, outline=0, width=lw); B.append(("trunk", trunk))
    if p(0.1):
        cl = [trunk[0] + 3, trunk[1] + 3, trunk[2] - 3, trunk[1] + th * .6]
        d.rectangle(cl, outline=0, width=1); B.append(("clothing", cl))
    two_d = p(0.1)
    for side in (-1, 1):                      # arms
        if not p(0.4):
            continue
        L = th * rng.uniform(0.6, 1.3)
        x0 = trunk[0] if side < 0 else trunk[2]
        y0 = trunk[1] + th * rng.uniform(0.05, 0.3)
        x1, y1 = x0 + side * L * .9, y0 + L * .35
        if two_d:
            arm = [min(x0, x1), y0, max(x0, x1), y1 + 12]
            d.polygon([(x0, y0), (x1, y1), (x1, y1 + 12), (x0, y0 + 12)], outline=0, width=lw)
        else:
            d.line([(x0, y0), (x1, y1)], fill=0, width=lw)
            arm = [min(x0, x1), y0 - lw, max(x0, x1), y1 + lw]
        B.append(("arm", arm))
        if p(0.2):
            hb = [x1 - 10, y1 - 8, x1 + 10, y1 + 12]
            d.ellipse(hb, outline=0, width=lw); B.append(("hand", hb))
            if p(0.0):
                for k in range(5):
                    fx = hb[0] + 4 * k
                    fb = [fx, hb[3], fx + 3, hb[3] + 10]
                    d.line([(fx + 1, hb[3]), (fx + 1, hb[3] + 10)], fill=0, width=1)
                    B.append(("finger", fb))
    for side in (-1, 1):                      # legs
        if not p(0.45):
            continue
        L = th * rng.uniform(0.9, 1.4)
        x0 = cx + side * tw * .3
        y0 = trunk[3]
        x1, y1 = x0 + side * 10, y0 + L
        d.line([(x0, y0), (x1, y1)], fill=0, width=lw)
        B.append(("leg", [min(x0, x1) - lw, y0, max(x0, x1) + lw, y1]))
        if p(0.2):
            fb = [x1 - 4, y1 - 6, x1 + side * 22 + 4, y1 + 4]
            fb = [min(fb[0], fb[2]), fb[1], max(fb[0], fb[2]), fb[3]]
            d.ellipse(fb, outline=0, width=lw); B.append(("foot", fb))
    if p(0.3):                                # face
        for side in (-1, 1):
            e = [cx + side * hr * .4 - 6, hy - hr * .3 - 4, cx + side * hr * .4 + 6, hy - hr * .3 + 4]
            d.ellipse(e, outline=0, width=2); B.append(("eye", e))
            if p(0.0):
                pp = [e[0] + 4, e[1] + 2, e[2] - 4, e[3] - 2]
                d.ellipse(pp, fill=0); B.append(("pupil", pp))
    if p(0.2):
        n = [cx - 4, hy - 6, cx + 4, hy + 8]; d.line([(cx, hy - 6), (cx, hy + 8)], fill=0, width=2)
        B.append(("nose", n))
    if p(0.3):
        m = [cx - hr * .4, hy + hr * .4, cx + hr * .4, hy + hr * .55]
        d.arc(m, 0, 180, fill=0, width=2); B.append(("mouth", m))
    if p(0.1):
        hb = [head[0], head[1] - 12, head[2], head[1] + hr * .5]
        for k in range(8):
            x = hb[0] + k * (hb[2] - hb[0]) / 7
            d.line([(x, hb[1]), (x, hb[3])], fill=0, width=1)
        B.append(("hair", hb))
    return im, B


groups = [f"{a}" for a in range(4, 12)]   # mimics eight age-group folders 4..11
coco = {"images": [], "annotations": [], "categories":
        [{"id": i + 1, "name": c} for i, c in enumerate(DETECTOR_CLASSES)]}
r1rows, k = [], 1
cid = {c: i + 1 for i, c in enumerate(DETECTOR_CLASSES)}
default_rules = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs/default.yaml"))["rules"]
for i in range(args.n):
    level = i % 8
    im, B = figure(level)
    g = groups[level]
    (root / "raw" / g).mkdir(parents=True, exist_ok=True)
    im.save(root / "raw" / g / f"img_{i:03d}.png")
    # file names after 01_inventory: dap_XXXX in sorted path order -> rebuilt below
    r1rows.append({"raw": str(root / "raw" / g / f"img_{i:03d}.png"), "boxes": B})

# replicate 01_inventory's naming (sorted rglob order) so annotations match
order = sorted(r1rows, key=lambda r: r["raw"])
cl1, cl2 = [], []
for j, r in enumerate(order):
    name = f"dap_{j:04d}.png"
    coco["images"].append({"id": j, "file_name": name, "width": S, "height": S})
    for lab, b in r["boxes"]:
        coco["annotations"].append({"id": k, "image_id": j, "category_id": cid[lab],
                                    "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "iscrowd": 0,
                                    "area": (b[2] - b[0]) * (b[3] - b[1])})
        k += 1
    dec, _ = score_geometry([{"label": l, "box": b, "score": 1} for l, b in r["boxes"]], 3.0, default_rules)
    for c in TIER_C:
        dec[c] = int(rng.random() < 0.4)
    dec, _ = mask_dependencies(dec)
    cl1.append({"file_name": name, **dec})
    cl2.append({"file_name": name, **{c: (v if rng.random() > .05 else 1 - v) for c, v in dec.items()}})

ann = root / "annotations"; ann.mkdir(parents=True, exist_ok=True)
(ann / "boxes_coco.json").write_text(json.dumps(coco))
pd.DataFrame(cl1)[["file_name"] + ALL_CRITERIA].to_csv(ann / "checklist_rater1.csv", index=False)
pd.DataFrame(cl2)[["file_name"] + ALL_CRITERIA].to_csv(ann / "checklist_rater2.csv", index=False)

cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs/default.yaml"))
cfg.update({"raw_dir": str(root / "raw"), "work_dir": str(root), "image_dir": str(root / "images"),
            "coco_json": str(ann / "boxes_coco.json"), "checklist_r1": str(ann / "checklist_rater1.csv"),
            "checklist_r2": str(ann / "checklist_rater2.csv"), "runs_dir": str(root / "runs"),
            "long_edge": S})
cfg["train"].update({"init": "none", "epochs": 1, "batch_size": 2, "num_workers": 0})
(root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"Synthetic corpus of {args.n} drawings in {root}")
