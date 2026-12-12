"""Step 2: preprocess every drawing (Section 3.4.1) and save it as
data/images/dap_XXXX.png. Annotate THESE images, not the originals, so the
boxes and the network input share one coordinate system.

Usage:  python scripts/02_preprocess.py --config configs/default.yaml
"""
import argparse, sys
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.pipeline import load_cfg
from dapscore.preprocess import preprocess

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
args = ap.parse_args()
cfg = load_cfg(args.config)

meta = pd.read_csv(Path(cfg["work_dir"]) / "metadata.csv")
out_dir = Path(cfg["image_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
log = []
for _, r in tqdm(meta.iterrows(), total=len(meta)):
    img, info = preprocess(r["orig_path"], cfg["long_edge"], cfg["pad_value"],
                           cfg["deskew_tolerance_deg"])
    cv2.imwrite(str(out_dir / r["file_name"]), img)
    log.append({"file_name": r["file_name"], **info})
pd.DataFrame(log).to_csv(Path(cfg["work_dir"]) / "preprocess_log.csv", index=False)
n_rot = sum(1 for x in log if x["deskew_deg"] != 0)
print(f"Saved {len(log)} images to {out_dir}. Deskewed: {n_rot}.")
