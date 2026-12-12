"""Step 4 (run after every annotation session): sanity-check boxes and checklists.

Checks: every drawing has boxes and a complete 0/1 checklist row; boxes lie
inside the image; Tier A checklist answers agree with the boxes (e.g. A_head=1
but no head box). Prints box counts per class and split.

Usage:  python scripts/04_check_annotations.py --config configs/default.yaml
"""
import argparse, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.data import load_checklist, load_coco
from dapscore.pipeline import load_cfg
from dapscore.schema import ALL_CRITERIA, DETECTOR_CLASSES, TIER_A

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
args = ap.parse_args()
cfg = load_cfg(args.config)

meta = pd.read_csv(Path(cfg["work_dir"]) / "metadata.csv").set_index("file_name")
coco = load_coco(cfg["coco_json"])
chk = load_checklist(cfg["checklist_r1"])
problems = []

for name in meta.index:
    if name not in coco or not coco[name]:
        problems.append((name, "no boxes"))
    if name not in chk.index:
        problems.append((name, "no checklist row"))
        continue
    row = chk.loc[name, ALL_CRITERIA]
    bad = [c for c in ALL_CRITERIA if str(row[c]).strip() not in {"0", "1", "0.0", "1.0"}]
    if bad:
        problems.append((name, f"checklist not 0/1 in {len(bad)} columns, e.g. {bad[:3]}"))
        continue
    labels = {a["label"] for a in coco.get(name, [])}
    for crit, cls in TIER_A.items():
        if crit in ("A_pupil", "A_nostril", "A_two_lips"):
            continue
        if int(float(row[crit])) == 1 and cls not in labels:
            problems.append((name, f"{crit}=1 but no '{cls}' box"))
        if int(float(row[crit])) == 0 and cls in labels:
            problems.append((name, f"{crit}=0 but a '{cls}' box exists (check the box convention)"))
    for a in coco.get(name, []):
        x1, y1, x2, y2 = a["box"]
        if x1 < -2 or y1 < -2 or x2 > cfg["long_edge"] + 2 or y2 > cfg["long_edge"] + 2:
            problems.append((name, f"{a['label']} box outside the image"))

counts = pd.DataFrame([{"split": meta.loc[n, "split"], "label": a["label"]}
                       for n, anns in coco.items() if n in meta.index for a in anns])
if not counts.empty:
    print("Boxes per class and split:")
    print(pd.crosstab(counts["label"], counts["split"], margins=True)
          .reindex(DETECTOR_CLASSES + ["All"]).fillna(0).astype(int).to_string())
print("\nPositive rate per criterion (rater 1):")
num = chk[ALL_CRITERIA].apply(pd.to_numeric, errors="coerce")
print(num.mean().round(2).to_string())
low = num.mean()[num.mean() < 0.05]
if len(low):
    print(f"\nBase rate < 5 % (Table 3.5 exclusion rule applies): {list(low.index)}")

print(f"\n{len(problems)} problems found.")
pd.DataFrame(problems, columns=["file_name", "problem"]).to_csv(
    Path(cfg["work_dir"]) / "annotation_problems.csv", index=False)
for p in problems[:30]:
    print("  ", p)
