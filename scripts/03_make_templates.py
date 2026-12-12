"""Step 3: create the annotation templates.

  data/annotations/checklist_rater1.csv   all drawings, one 0/1 column per criterion
  data/annotations/checklist_rater2.csv   test split only (second, independent rater)
  data/annotations/labelstudio_config.xml paste into Label Studio > Labeling Interface
  data/annotations/cvat_labels.json       paste into CVAT > Project > Raw labels

Usage:  python scripts/03_make_templates.py --config configs/default.yaml
"""
import argparse, json, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.pipeline import load_cfg
from dapscore.schema import ALL_CRITERIA, DETECTOR_CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--force", action="store_true", help="overwrite existing checklists")
args = ap.parse_args()
cfg = load_cfg(args.config)

meta = pd.read_csv(Path(cfg["work_dir"]) / "metadata.csv")
ann = Path(cfg["work_dir"]) / "annotations"
ann.mkdir(parents=True, exist_ok=True)

for path, subset in ((cfg["checklist_r1"], meta),
                     (cfg["checklist_r2"], meta[meta["split"] == "test"])):
    if Path(path).exists() and not args.force:
        print(f"{path} exists, not overwritten (use --force).")
        continue
    t = pd.DataFrame({"file_name": subset["file_name"]})
    for c in ALL_CRITERIA:
        t[c] = ""
    t["notes"] = ""
    t.to_csv(path, index=False)
    print(f"Wrote {path} ({len(t)} rows)")

colours = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0",
           "#f032e6", "#bcf60c", "#fabebe", "#008080", "#e6beff", "#9a6324", "#800000",
           "#aaffc3", "#808000", "#000075", "#808080"]
xml = ['<View>', '  <Image name="image" value="$image" zoom="true"/>',
       '  <RectangleLabels name="label" toName="image">']
xml += [f'    <Label value="{c}" background="{colours[i]}"/>' for i, c in enumerate(DETECTOR_CLASSES)]
xml += ['  </RectangleLabels>', '</View>']
(ann / "labelstudio_config.xml").write_text("\n".join(xml))
(ann / "cvat_labels.json").write_text(json.dumps(
    [{"name": c, "color": colours[i], "type": "rectangle", "attributes": []}
     for i, c in enumerate(DETECTOR_CLASSES)], indent=2))
print("Wrote Label Studio and CVAT label configs to", ann)
