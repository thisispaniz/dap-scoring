"""Step 6: run the trained network on a split and store the RAW outputs
(all detections with score >= 0.01, Tier C probabilities). Thresholds are
applied later, so calibration never needs the GPU again.

Usage:  python scripts/06_predict.py --config configs/default.yaml --ckpt runs/run1/best.pt --split val
        python scripts/06_predict.py ... --split test
Output: runs/<run>/pred_<split>.json
"""
import argparse, json, sys
from pathlib import Path

import cv2
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.pipeline import load_cfg, load_model, raw_predict

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--split", default="test", choices=["train", "val", "test"])
args = ap.parse_args()
cfg = load_cfg(args.config)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(args.ckpt, dev)

meta = pd.read_csv(Path(cfg["work_dir"]) / "metadata.csv")
files = meta.loc[meta.split == args.split, "file_name"].tolist()
out = {}
for f in tqdm(files):
    grey = cv2.imread(str(Path(cfg["image_dir"]) / f), cv2.IMREAD_GRAYSCALE)
    dets, q = raw_predict(model, grey, dev)
    out[f] = {"detections": dets, "quality": q}
dst = Path(args.ckpt).parent / f"pred_{args.split}.json"
dst.write_text(json.dumps(out))
print(f"Saved raw predictions for {len(out)} drawings to {dst}")
