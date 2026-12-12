"""Make Label Studio import files (used in Step 5, staged annotation).

Round 1 (hand annotation of ~150 training drawings, no predictions):
  python scripts/12_labelstudio_tasks.py --round1 150
Round 2 (pre-annotations from the preliminary detector for the remaining
training and validation drawings; the TEST split is never pre-annotated):
  python scripts/12_labelstudio_tasks.py --pred runs/prelim/pred_train.json runs/prelim/pred_val.json
Test split (annotated from scratch, no predictions):
  python scripts/12_labelstudio_tasks.py --test

Images are referenced through Label Studio's local-file serving, so start
Label Studio with (from inside the dap-scoring folder):
  LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
  LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=$(pwd)/data label-studio start
Output: data/annotations/ls_<name>.json  -> Label Studio > Import
"""
import argparse, json, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.data import load_coco
from dapscore.pipeline import load_cfg

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--round1", type=int, help="number of training drawings for hand annotation")
ap.add_argument("--pred", nargs="+", help="pred_*.json files from scripts/06_predict.py")
ap.add_argument("--test", action="store_true")
ap.add_argument("--min_score", type=float, default=0.5)
args = ap.parse_args()
cfg = load_cfg(args.config)
meta = pd.read_csv(Path(cfg["work_dir"]) / "metadata.csv")
S = cfg["long_edge"]
url = lambda f: f"/data/local-files/?d=images/{f}"
out_dir = Path(cfg["work_dir"]) / "annotations"
out_dir.mkdir(parents=True, exist_ok=True)

if args.round1:
    tr = meta[meta.split == "train"]
    pick = tr.groupby("group", group_keys=False).apply(
        lambda g: g.sample(max(1, round(args.round1 * len(g) / len(tr))), random_state=cfg["seed"]))
    tasks = [{"data": {"image": url(f)}} for f in sorted(pick.file_name)]
    name = "round1"
elif args.test:
    tasks = [{"data": {"image": url(f)}} for f in sorted(meta[meta.split == "test"].file_name)]
    name = "test"
elif args.pred:
    done = set(load_coco(cfg["coco_json"])) if Path(cfg["coco_json"]).exists() else set()
    test = set(meta[meta.split == "test"].file_name)
    tasks = []
    for p in args.pred:
        for f, r in json.loads(Path(p).read_text()).items():
            if f in done or f in test:
                continue
            res = []
            for d in r["detections"]:
                if d["score"] < args.min_score:
                    continue
                x1, y1, x2, y2 = d["box"]
                res.append({"from_name": "label", "to_name": "image", "type": "rectanglelabels",
                            "original_width": S, "original_height": S, "image_rotation": 0,
                            "value": {"x": 100 * x1 / S, "y": 100 * y1 / S, "width": 100 * (x2 - x1) / S,
                                      "height": 100 * (y2 - y1) / S, "rotation": 0,
                                      "rectanglelabels": [d["label"]]}})
            tasks.append({"data": {"image": url(f)},
                          "predictions": [{"model_version": "preliminary", "result": res}]})
    name = "preannotated"
else:
    sys.exit("Choose --round1 N, --pred FILES or --test")

dst = out_dir / f"ls_{name}.json"
dst.write_text(json.dumps(tasks))
print(f"{len(tasks)} tasks -> {dst}")
