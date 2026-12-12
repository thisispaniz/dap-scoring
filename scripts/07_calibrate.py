"""Step 7: calibrate every threshold, then freeze them (Section 3.5.3).

  (a) Tier B rule thresholds: fitted on the TRAINING split, using the
      annotated boxes and rater 1's checklist, by grid search maximising
      Cohen's kappa. A sensitivity table/figure is saved for every threshold.
  (b) Per-class detection confidence thresholds: VALIDATION split, max F1 at IoU 0.5.
  (c) Tier C probability thresholds: VALIDATION split, max F1 against rater 1.

Usage:  python scripts/07_calibrate.py --config configs/default.yaml --run runs/run1
Output: configs/calibrated.yaml, <run>/sensitivity.csv, <run>/fig_sensitivity.png
"""
import argparse, copy, itertools, json, sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.data import load_checklist, load_coco
from dapscore.metrics import best_threshold_per_class, kappa
from dapscore.pipeline import load_cfg
from dapscore.preprocess import median_stroke_width
from dapscore.rules import nms, tier_b
from dapscore.schema import DETECTOR_CLASSES, TIER_C

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--run", required=True)
ap.add_argument("--out", default="configs/calibrated.yaml")
args = ap.parse_args()
cfg = load_cfg(args.config)
run = Path(args.run)

meta = pd.read_csv(Path(cfg["work_dir"]) / "metadata.csv")
coco = load_coco(cfg["coco_json"])
chk = load_checklist(cfg["checklist_r1"])

# ------------------------------------------------ (a) rule thresholds, train split
train = [f for f in meta.loc[meta.split == "train", "file_name"] if f in coco and f in chk.index]
print(f"Calibrating rules on {len(train)} training drawings (annotated boxes)...")
cache = []
for f in train:
    grey = cv2.imread(str(Path(cfg["image_dir"]) / f), cv2.IMREAD_GRAYSCALE)
    dets = nms([{**a, "score": 1.0} for a in coco[f]], cfg["rules"]["nms_iou"])
    cache.append((f, dets, median_stroke_width(grey)))


def agreement(th, crits):
    pred = {c: [] for c in crits}
    for f, dets, s in cache:
        res = {x["criterion"]: x["decision"] for x in tier_b(dets, s, th)}
        for c in crits:
            pred[c].append(res[c])
    ks = [kappa(chk.loc[[f for f, _, _ in cache], c].astype(int).values, pred[c]) for c in crits]
    ks = [k for k in ks if not np.isnan(k)]
    return float(np.mean(ks)) if ks else -1.0


R = copy.deepcopy(cfg["rules"])
lin = lambda a, b, n: [float(round(x, 3)) for x in np.linspace(a, b, n)]
SEARCH = [  # (threshold names, grid per name, criteria it governs)
    (["head_trunk_ratio"], "interval", lin(0.02, 0.6, 15), lin(0.2, 1.5, 15), ["B_head_trunk_prop"]),
    (["arm_trunk_ratio"], "interval", lin(0.2, 1.2, 11), lin(0.8, 3.0, 12), ["B_arm_prop"]),
    (["leg_trunk_ratio"], "interval", lin(0.3, 1.5, 13), lin(1.0, 3.5, 11), ["B_leg_prop"]),
    (["attach_gap"], "scalar", lin(0.0, 0.5, 11), None, ["B_arm_attach", "B_leg_attach"]),
    (["arm_attach_upper"], "scalar", lin(0.15, 0.6, 10), None, ["B_arm_attach"]),
    (["leg_attach_lower"], "scalar", lin(0.5, 0.95, 10), None, ["B_leg_attach"]),
    (["two_d_factor"], "scalar", lin(1.0, 6.0, 11), None, ["B_arms_2d", "B_legs_2d"]),
    (["sym_offset", "sym_size"], "pair", lin(0.05, 0.6, 12), lin(0.05, 0.6, 12), ["B_arm_symmetry"]),
    (["eye_sym_offset", "eye_sym_size"], "pair", lin(0.05, 0.6, 12), lin(0.05, 0.6, 12), ["B_eye_symmetry"]),
    (["face_tolerance"], "scalar", lin(0.0, 0.3, 7), None, ["B_face_order"]),
]
sens = []
for names, kind, g1, g2, crits in SEARCH:
    best = (-2, None)
    if kind == "scalar":
        for v in g1:
            th = {**R, names[0]: v}
            k = agreement(th, crits)
            sens.append({"threshold": names[0], "value": v, "kappa": k})
            if k > best[0]:
                best = (k, {names[0]: v})
    elif kind == "interval":
        for lo, hi in itertools.product(g1, g2):
            if lo >= hi:
                continue
            k = agreement({**R, names[0]: [lo, hi]}, crits)
            if k > best[0]:
                best = (k, {names[0]: [lo, hi]})
        lo_b, hi_b = best[1][names[0]]   # 1-D sensitivity around the optimum
        for lo in g1:
            if lo < hi_b:
                sens.append({"threshold": names[0] + " (lower)", "value": lo,
                             "kappa": agreement({**R, names[0]: [lo, hi_b]}, crits)})
        for hi in g2:
            if hi > lo_b:
                sens.append({"threshold": names[0] + " (upper)", "value": hi,
                             "kappa": agreement({**R, names[0]: [lo_b, hi]}, crits)})
    else:  # pair of scalars
        for a, b in itertools.product(g1, g2):
            k = agreement({**R, names[0]: a, names[1]: b}, crits)
            if k > best[0]:
                best = (k, {names[0]: a, names[1]: b})
        for a in g1:
            sens.append({"threshold": names[0], "value": a,
                         "kappa": agreement({**R, **best[1], names[0]: a}, crits)})
        for b in g2:
            sens.append({"threshold": names[1], "value": b,
                         "kappa": agreement({**R, **best[1], names[1]: b}, crits)})
    R.update(best[1])
    print(f"  {', '.join(names)} -> {best[1]}  (kappa {best[0]:.3f})")

S = pd.DataFrame(sens)
S.to_csv(run / "sensitivity.csv", index=False)
ths = S["threshold"].unique()
cols = 4
fig, axes = plt.subplots(int(np.ceil(len(ths) / cols)), cols, figsize=(12, 2.6 * np.ceil(len(ths) / cols)),
                         squeeze=False)
for ax, t in zip(axes.flat, ths):
    d = S[S.threshold == t]
    ax.plot(d["value"], d["kappa"], marker="o", ms=3, color="#1f4e79")
    ax.set_title(t, fontsize=9); ax.set_ylim(-0.1, 1.0); ax.grid(alpha=.3)
    ax.set_xlabel("threshold value", fontsize=8); ax.set_ylabel("kappa", fontsize=8)
for ax in axes.flat[len(ths):]:
    ax.axis("off")
fig.tight_layout(); fig.savefig(run / "fig_sensitivity.png", dpi=300)

# ------------------------------------------------ (b) + (c) validation split
pv = json.loads((run / "pred_val.json").read_text())
val = [f for f in pv if f in coco and f in chk.index]
score_th = best_threshold_per_class({f: pv[f]["detections"] for f in val},
                                    {f: coco[f] for f in val}, DETECTOR_CLASSES)
q_th = {}
for c in TIER_C:
    y = chk.loc[val, c].astype(int).values
    p = np.array([pv[f]["quality"][c] for f in val])
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    q_th[c] = float(max(grid, key=lambda t: f1_score(y, p >= t, zero_division=0)))

new = copy.deepcopy(cfg)
new["rules"] = R
new["score_thresholds"] = score_th
new["quality_thresholds"] = q_th
Path(args.out).write_text(yaml.safe_dump(new, sort_keys=False))
print(f"\nFrozen thresholds written to {args.out}. Do not change them after looking at the test split.")
