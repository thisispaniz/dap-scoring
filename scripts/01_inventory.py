"""Step 1: list every drawing in the Kaggle folder, record its age-group folder,
find exact duplicates, and make the stratified train/val/test split.

Usage:  python scripts/01_inventory.py --config configs/default.yaml
Output: data/metadata.csv  (one row per drawing, with its split)
"""
import argparse, hashlib, sys
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.pipeline import load_cfg

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
args = ap.parse_args()
cfg = load_cfg(args.config)
raw = Path(cfg["raw_dir"])

rows = []
for p in sorted(raw.rglob("*")):
    if p.suffix.lower() not in EXTS:
        continue
    with Image.open(p) as im:
        w, h = im.size
        mode = im.mode
    rows.append({"orig_path": str(p), "group": p.parent.name, "width": w, "height": h,
                 "mode": mode, "md5": hashlib.md5(p.read_bytes()).hexdigest()})
df = pd.DataFrame(rows)
if df.empty:
    sys.exit(f"No images found under {raw}. Check raw_dir in the config.")

dup = df[df.duplicated("md5", keep="first")]
if len(dup):
    print(f"WARNING: {len(dup)} exact duplicate files dropped (same bytes):")
    print(dup[["orig_path"]].to_string(index=False))
df = df.drop_duplicates("md5").reset_index(drop=True)
df["file_name"] = [f"dap_{i:04d}.png" for i in range(len(df))]

# stratified split by the age-group folder
s = cfg["split"]
train, rest = train_test_split(df, test_size=1 - s["train"], stratify=df["group"],
                               random_state=cfg["seed"])
val, test = train_test_split(rest, test_size=s["test"] / (s["val"] + s["test"]),
                             stratify=rest["group"], random_state=cfg["seed"])
df["split"] = "train"
df.loc[val.index, "split"] = "val"
df.loc[test.index, "split"] = "test"

out = Path(cfg["work_dir"]) / "metadata.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)

print(f"\n{len(df)} drawings written to {out}\n")
print("Drawings per group and split (copy this into the data statement):")
print(pd.crosstab(df["group"], df["split"], margins=True).to_string())
print("\nImage sizes (pixels):")
print(df[["width", "height"]].describe().round(0).to_string())
print("\nColour modes:", df["mode"].value_counts().to_dict())
