"""End-to-end scoring of one drawing: stages 1-6 plus the evidence record."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import yaml

from .aggregate import aggregate
from .model import DAPScorer
from .preprocess import median_stroke_width
from .rules import score_geometry
from .schema import ID_TO_CLASS, TIER_C


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = DAPScorer(init="none", image_size=ck.get("image_size", 1024))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def to_tensor(grey: np.ndarray, device="cpu"):
    return torch.from_numpy(grey).float().div(255).unsqueeze(0).repeat(3, 1, 1).to(device)


@torch.no_grad()
def raw_predict(model, grey, device="cpu"):
    """All detections (score >= 0.01) and Tier C probabilities."""
    dets, q = model([to_tensor(grey, device)])
    d = dets[0]
    out = [{"label": ID_TO_CLASS[int(l)], "box": [float(v) for v in b], "score": float(s)}
           for b, l, s in zip(d["boxes"].cpu(), d["labels"].cpu(), d["scores"].cpu())]
    probs = torch.sigmoid(q[0]).cpu().numpy()
    return out, {c: float(p) for c, p in zip(TIER_C, probs)}


def filter_dets(dets, score_thresholds, default=0.5):
    return [d for d in dets if d["score"] >= score_thresholds.get(d["label"], default)]


def decide(dets, qprobs, grey, cfg):
    """Apply thresholds, rules and aggregation. `dets` are raw detections."""
    kept = filter_dets(dets, cfg.get("score_thresholds") or {})
    stroke = median_stroke_width(grey)
    geo, traces = score_geometry(kept, stroke, cfg["rules"], cfg["rules"]["nms_iou"])
    qt = cfg.get("quality_thresholds") or {}
    for c, p in qprobs.items():
        geo[c] = int(p >= qt.get(c, 0.5))
        traces.append({"criterion": c, "measured": "quality head probability",
                       "value": round(p, 3), "allowed": f">= {qt.get(c, 0.5)}",
                       "decision": geo[c], "evidence": ["Grad-CAM"]})
    agg = aggregate(geo)
    for t in traces:                 # record masking in the trace
        t["final"] = agg["decisions"][t["criterion"]]
        t["masked"] = t["criterion"] in agg["masked_items"]
    return {"detections": kept, "stroke_width": stroke, "traces": traces, **agg}


COLOURS = {}


def draw_boxes(grey, dets):
    img = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    rng = np.random.default_rng(3)
    for d in dets:
        c = COLOURS.setdefault(d["label"], tuple(int(x) for x in rng.integers(30, 220, 3)))
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        cv2.putText(img, f"{d['label']} {d['score']:.2f}", (x1, max(y1 - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
