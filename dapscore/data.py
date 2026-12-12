"""Dataset loading: COCO boxes + criterion checklist + split file, and the
geometry-safe augmentation policy of Table 3.9."""
from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from .schema import ALL_CRITERIA, CLASS_TO_ID, DETECTOR_CLASSES, TIER_C


def clean_name(name: str) -> str:
    """Label Studio prefixes uploads with a hash ('3f9a1c2e-dap_0001.png').
    Reduce any path or prefixed name to the canonical 'dap_XXXX.png'."""
    base = Path(str(name)).name
    m = re.search(r"dap_\d{4}\.png$", base)
    return m.group(0) if m else base


def load_coco(path):
    """Returns {file_name: [{"label": str, "box": [x1,y1,x2,y2]}]}.
    Category names are matched case-insensitively to DETECTOR_CLASSES."""
    coco = json.loads(Path(path).read_text())
    cat = {c["id"]: c["name"].strip().lower() for c in coco["categories"]}
    unknown = set(cat.values()) - set(DETECTOR_CLASSES)
    if unknown:
        raise ValueError(f"Unknown label names in COCO file: {sorted(unknown)}")
    imgs = {i["id"]: clean_name(i["file_name"]) for i in coco["images"]}
    out = {name: [] for name in imgs.values()}
    for a in coco["annotations"]:
        x, y, bw, bh = a["bbox"]
        if bw <= 1 or bh <= 1:
            continue
        out[imgs[a["image_id"]]].append({"label": cat[a["category_id"]],
                                         "box": [x, y, x + bw, y + bh]})
    return out


def load_checklist(path):
    df = pd.read_csv(path)
    missing = [c for c in ALL_CRITERIA if c not in df.columns]
    if missing:
        raise ValueError(f"Checklist is missing columns: {missing}")
    df["file_name"] = df["file_name"].map(clean_name)
    return df.set_index("file_name")


# -------------------------------------------------------------- augmentation
def augment(img: np.ndarray, boxes: np.ndarray, cfg: dict, rng: random.Random):
    """img: HxW uint8 grey; boxes: Nx4. Only Table 3.9 'Permitted' transforms.
    Rotation + translation + UNIFORM scale are one affine; boxes are mapped by
    transforming their four corners (rotation of 5 deg enlarges boxes by <9 %)."""
    H, W = img.shape
    ang = rng.uniform(-cfg["rotate_deg"], cfg["rotate_deg"])
    s = rng.uniform(*cfg["scale_range"])
    tx = rng.uniform(-cfg["translate_frac"], cfg["translate_frac"]) * W
    ty = rng.uniform(-cfg["translate_frac"], cfg["translate_frac"]) * H
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, s)
    M[:, 2] += (tx, ty)
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
    if len(boxes):
        x1, y1, x2, y2 = boxes.T
        corners = np.stack([np.stack([x1, y1], 1), np.stack([x2, y1], 1),
                            np.stack([x1, y2], 1), np.stack([x2, y2], 1)], 1)  # N,4,2
        ones = np.ones((*corners.shape[:2], 1))
        tc = np.concatenate([corners, ones], 2) @ M.T                          # N,4,2
        boxes = np.concatenate([tc.min(1), tc.max(1)], 1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H - 1)
    # photometric: brightness, contrast, paper tint (a smooth gradient)
    f = img.astype(np.float32)
    f = (f - 128) * (1 + rng.uniform(-cfg["contrast"], cfg["contrast"])) + 128
    f += 255 * rng.uniform(-cfg["brightness"], cfg["brightness"])
    gy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    f -= 255 * cfg["paper_tint"] * rng.random() * gy * (f > 128)   # tint paper, not strokes
    return np.clip(f, 0, 255).astype(np.uint8), boxes


class DAPDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, files, coco, checklist, aug_cfg=None, seed=0):
        self.image_dir = Path(image_dir)
        self.files = list(files)
        self.coco, self.check = coco, checklist
        self.aug_cfg = aug_cfg
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        name = self.files[i]
        img = cv2.imread(str(self.image_dir / name), cv2.IMREAD_GRAYSCALE)
        anns = self.coco.get(name, [])
        boxes = np.array([a["box"] for a in anns], dtype=np.float32).reshape(-1, 4)
        labels = np.array([CLASS_TO_ID[a["label"]] for a in anns], dtype=np.int64)
        if self.aug_cfg:
            img, boxes = augment(img, boxes, self.aug_cfg, self.rng)
            keep = ((boxes[:, 2] - boxes[:, 0]) > 1) & ((boxes[:, 3] - boxes[:, 1]) > 1)
            boxes, labels = boxes[keep], labels[keep]
        t = torch.from_numpy(img).float().div(255).unsqueeze(0).repeat(3, 1, 1)
        q = torch.tensor([float(self.check.loc[name, c]) for c in TIER_C])
        target = {"boxes": torch.from_numpy(boxes).float(),
                  "labels": torch.from_numpy(labels)}
        return t, target, q, name


def collate(batch):
    imgs, targets, qs, names = zip(*batch)
    return list(imgs), list(targets), torch.stack(qs), list(names)
