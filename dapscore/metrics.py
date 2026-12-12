"""Agreement statistics used in Chapter 4."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(set(a) | set(b)) < 2:        # both constant and equal -> undefined
        return np.nan
    return cohen_kappa_score(a, b)


def pabak(a, b):
    """Prevalence-adjusted bias-adjusted kappa = 2*Po - 1 (binary items)."""
    po = np.mean(np.asarray(a) == np.asarray(b))
    return 2 * po - 1


def binary_report(ref, pred):
    ref, pred = np.asarray(ref, int), np.asarray(pred, int)
    return {"n": len(ref), "prevalence": ref.mean(),
            "agreement": np.mean(ref == pred), "kappa": kappa(ref, pred),
            "pabak": pabak(ref, pred),
            "f1": f1_score(ref, pred, zero_division=0)}


def bootstrap_ci(fn, *arrays, n=2000, seed=0, alpha=0.05):
    """Percentile bootstrap CI over drawings (rows)."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(x) for x in arrays]
    m = len(arrays[0])
    vals = []
    for _ in range(n):
        idx = rng.integers(0, m, m)
        v = fn(*[x[idx] for x in arrays])
        if v is not None and not np.isnan(v):
            vals.append(v)
    if not vals:
        return (np.nan, np.nan)
    return tuple(np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def icc_a1(x, y):
    """ICC(2,1): two-way random effects, absolute agreement, single rater
    (Koo & Li, 2016). Computed directly from the ANOVA mean squares."""
    data = np.column_stack([x, y]).astype(float)
    n, k = data.shape
    gm = data.mean()
    ss_r = k * ((data.mean(1) - gm) ** 2).sum()
    ss_c = n * ((data.mean(0) - gm) ** 2).sum()
    ss_t = ((data - gm) ** 2).sum()
    ss_e = ss_t - ss_r - ss_c
    msr, msc, mse = ss_r / (n - 1), ss_c / (k - 1), ss_e / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denom) if denom else np.nan


def bland_altman(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    bias, sd = d.mean(), d.std(ddof=1)
    return {"bias": bias, "sd": sd, "loa_low": bias - 1.96 * sd,
            "loa_high": bias + 1.96 * sd, "mae": np.abs(d).mean()}


def total_report(x, y):
    ba = bland_altman(x, y)
    lo, hi = bootstrap_ci(icc_a1, x, y)
    return {"icc_a1": icc_a1(x, y), "icc_ci_low": lo, "icc_ci_high": hi,
            "mae": ba["mae"], "bias": ba["bias"],
            "loa_low": ba["loa_low"], "loa_high": ba["loa_high"]}


# ------------------------------------------------ detection matching (per class)
def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def match_counts(preds, gts, iou_thr=0.5):
    """Greedy matching for one class in one image. Returns tp, fp, fn."""
    used, tp = set(), 0
    for p in sorted(preds, key=lambda d: -d["score"]):
        best, bi = 0, None
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = _iou(p["box"], g)
            if v > best:
                best, bi = v, j
        if best >= iou_thr:
            used.add(bi)
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def best_threshold_per_class(pred_by_img, gt_by_img, classes, grid=None):
    """Choose each class's confidence threshold by max F1 at IoU 0.5 (val split)."""
    grid = grid if grid is not None else np.round(np.arange(0.05, 0.96, 0.05), 2)
    out = {}
    for c in classes:
        best = (0.5, -1)
        for t in grid:
            TP = FP = FN = 0
            for name, gts in gt_by_img.items():
                p = [d for d in pred_by_img.get(name, []) if d["label"] == c and d["score"] >= t]
                g = [a["box"] for a in gts if a["label"] == c]
                tp, fp, fn = match_counts(p, g)
                TP, FP, FN = TP + tp, FP + fp, FN + fn
            f1 = 2 * TP / (2 * TP + FP + FN) if (TP + FP + FN) else 0
            if f1 > best[1]:
                best = (float(t), f1)
        out[c] = best[0]
    return out


def coco_map(pred_by_img, gt_by_img, classes):
    """COCO mAP@[.5:.95] and AP50, overall and per class (pycocotools)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io
    names = sorted(gt_by_img)
    cid = {c: i + 1 for i, c in enumerate(classes)}
    gt = {"images": [{"id": i, "file_name": n} for i, n in enumerate(names)],
          "categories": [{"id": v, "name": k} for k, v in cid.items()], "annotations": []}
    dt = []
    k = 1
    for i, n in enumerate(names):
        for a in gt_by_img[n]:
            x1, y1, x2, y2 = a["box"]
            gt["annotations"].append({"id": k, "image_id": i, "category_id": cid[a["label"]],
                                      "bbox": [x1, y1, x2 - x1, y2 - y1],
                                      "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
            k += 1
        for d in pred_by_img.get(n, []):
            x1, y1, x2, y2 = d["box"]
            dt.append({"image_id": i, "category_id": cid[d["label"]],
                       "bbox": [x1, y1, x2 - x1, y2 - y1], "score": d["score"]})
    with contextlib.redirect_stdout(io.StringIO()):
        G = COCO()
        G.dataset = gt
        G.createIndex()
        if not dt:
            return {"mAP": 0.0, "AP50": 0.0, "per_class": {}}
        D = G.loadRes(dt)
        E = COCOeval(G, D, "bbox")
        E.params.maxDets = [1, 10, 150]
        E.evaluate(); E.accumulate(); E.summarize()
    per = {}
    prec = E.eval["precision"]  # T,R,K,A,M
    for c, i in cid.items():
        p50 = prec[0, :, i - 1, 0, -1]
        pall = prec[:, :, i - 1, 0, -1]
        per[c] = {"AP50": float(p50[p50 > -1].mean()) if (p50 > -1).any() else np.nan,
                  "AP": float(pall[pall > -1].mean()) if (pall > -1).any() else np.nan}
    return {"mAP": max(float(E.stats[0]), 0.0), "AP50": max(float(E.stats[1]), 0.0), "per_class": per}
