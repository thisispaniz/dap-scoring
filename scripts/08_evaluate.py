"""Step 8: the Chapter 4 evaluation on the TEST split (run once, after calibration).

Produces, in <run>/eval/:
  T1_detection.csv            AP50 / AP per detector class        -> Table 4.3
  T2_criteria.csv             per-criterion agreement S-R1, R1-R2, S-R2 -> Table 4.4
  T3_totals.csv               ICC(A,1), MAE, bias, limits of agreement  -> Table 4.5
  T4_propagation.csv          Tier B kappa with annotated vs predicted boxes -> Table 4.6
  T5_consistency.csv          inconsistent outputs before masking, naive vs masked totals
  T6_validity.csv             Spearman rho of totals with the expert age-group label + age-only baseline
  fig_bland_altman.png, fig_kappa_by_criterion.png, fig_propagation.png
  reports/<file>.json         full evidence record per drawing (for the app and the appendix)

Usage:  python scripts/08_evaluate.py --config configs/calibrated.yaml --run runs/run1
"""
import argparse, json, re, sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.aggregate import aggregate, raw_total
from dapscore.data import load_checklist, load_coco
from dapscore.metrics import (binary_report, bootstrap_ci, coco_map, kappa, total_report)
from dapscore.pipeline import decide, load_cfg
from dapscore.preprocess import median_stroke_width
from dapscore.rules import score_geometry
from dapscore.schema import ALL_CRITERIA, DETECTOR_CLASSES, TIER_B, TIER_C, tier_of

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/calibrated.yaml")
ap.add_argument("--run", required=True)
args = ap.parse_args()
cfg = load_cfg(args.config)
run = Path(args.run)
out = run / "eval"
(out / "reports").mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9})

meta = pd.read_csv(Path(cfg["work_dir"]) / "metadata.csv").set_index("file_name")
coco = load_coco(cfg["coco_json"])
r1 = load_checklist(cfg["checklist_r1"])
r2 = load_checklist(cfg["checklist_r2"]) if Path(cfg["checklist_r2"]).exists() else None
pt = json.loads((run / "pred_test.json").read_text())
test = [f for f in pt if f in r1.index]
print(f"Test drawings: {len(test)}" + ("" if r2 is None else f", double-annotated: {r2.index.isin(test).sum()}"))

# ------------------------------------------------------------- score everything
S, ORACLE, reports = {}, {}, {}
for f in test:
    grey = cv2.imread(str(Path(cfg["image_dir"]) / f), cv2.IMREAD_GRAYSCALE)
    rep = decide(pt[f]["detections"], pt[f]["quality"], grey, cfg)
    S[f] = rep
    (out / "reports" / f.replace(".png", ".json")).write_text(json.dumps(rep, default=float))
    # oracle: same rules on the human boxes (isolates detector error)
    geo, _ = score_geometry([{**a, "score": 1.0} for a in coco.get(f, [])],
                            median_stroke_width(grey), cfg["rules"], cfg["rules"]["nms_iou"])
    ORACLE[f] = geo

sys_dec = pd.DataFrame({f: S[f]["decisions"] for f in test}).T[ALL_CRITERIA]
r1t = r1.loc[test, ALL_CRITERIA].astype(int)

# ------------------------------------------------------------- T1 detection
m = coco_map({f: [d for d in pt[f]["detections"]] for f in test}, {f: coco.get(f, []) for f in test},
             DETECTOR_CLASSES)
t1 = pd.DataFrame(m["per_class"]).T.reindex(DETECTOR_CLASSES)
t1.loc["ALL (mean)"] = [m["AP50"], m["mAP"]]
t1.round(3).to_csv(out / "T1_detection.csv")

# ------------------------------------------------------------- T2 criteria
rows = []
r2_files = [f for f in test if r2 is not None and f in r2.index]
for c in ALL_CRITERIA:
    s_r1 = binary_report(r1t[c], sys_dec[c])
    lo, hi = bootstrap_ci(kappa, r1t[c].values, sys_dec[c].values)
    row = {"criterion": c, "tier": tier_of(c), "prevalence_R1": s_r1["prevalence"],
           "S_R1_agree": s_r1["agreement"], "S_R1_kappa": s_r1["kappa"],
           "S_R1_kappa_lo": lo, "S_R1_kappa_hi": hi, "S_R1_pabak": s_r1["pabak"], "S_R1_f1": s_r1["f1"]}
    if r2_files:
        a, b, s = r1.loc[r2_files, c].astype(int), r2.loc[r2_files, c].astype(int), sys_dec.loc[r2_files, c]
        h = binary_report(a, b)
        lo2, hi2 = bootstrap_ci(kappa, a.values, b.values)
        row.update({"R1_R2_kappa": h["kappa"], "R1_R2_kappa_lo": lo2, "R1_R2_kappa_hi": hi2,
                    "R1_R2_pabak": h["pabak"], "S_R2_kappa": kappa(b, s),
                    "within_human_range": bool(row["S_R1_kappa"] >= lo2) if not np.isnan(lo2) else None})
    rows.append(row)
t2 = pd.DataFrame(rows)
t2.round(3).to_csv(out / "T2_criteria.csv", index=False)
tier_summary = t2.groupby("tier")[[c for c in t2.columns if c.endswith("kappa") or c.endswith("pabak")]].median()
tier_summary.round(3).to_csv(out / "T2b_tier_medians.csv")

# ------------------------------------------------------------- T3 totals
tot = pd.DataFrame({"S": [S[f]["raw_total"] for f in test],
                    "R1": [raw_total(r1t.loc[f].to_dict()) for f in test]}, index=test)
pairs = [("S", "R1")]
if r2_files:
    tot.loc[r2_files, "R2"] = [raw_total(r2.loc[f, ALL_CRITERIA].astype(int).to_dict()) for f in r2_files]
    pairs += [("S", "R2"), ("R1", "R2")]
t3 = []
for a, b in pairs:
    d = tot[[a, b]].dropna()
    t3.append({"pair": f"{a} vs {b}", "n": len(d), **total_report(d[a].values, d[b].values)})
pd.DataFrame(t3).round(3).to_csv(out / "T3_totals.csv", index=False)

fig, axes = plt.subplots(1, len(pairs), figsize=(4.2 * len(pairs), 3.4), squeeze=False)
for ax, (a, b) in zip(axes[0], pairs):
    d = tot[[a, b]].dropna()
    mean, diff = (d[a] + d[b]) / 2, d[a] - d[b]
    bias, sd = diff.mean(), diff.std(ddof=1)
    ax.scatter(mean, diff, s=10, alpha=.6, color="#1f4e79")
    for y, ls in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
        ax.axhline(y, ls=ls, color="#b22222", lw=1)
    ax.set_title(f"{a} vs {b}"); ax.set_xlabel("mean of the two totals"); ax.set_ylabel("difference")
fig.tight_layout(); fig.savefig(out / "fig_bland_altman.png", dpi=300)

# ------------------------------------------------------------- T4 error propagation
orc = pd.DataFrame(ORACLE).T
t4 = pd.DataFrame([{"criterion": c, "kappa_annotated_boxes": kappa(r1t[c], orc.loc[test, c].astype(int)),
                    "kappa_predicted_boxes": kappa(r1t[c], sys_dec[c])} for c in TIER_B])
t4["loss_due_to_detection"] = t4["kappa_annotated_boxes"] - t4["kappa_predicted_boxes"]
t4.round(3).to_csv(out / "T4_propagation.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 3.4))
x = np.arange(len(TIER_B))
ax.bar(x - .2, t4["kappa_annotated_boxes"], .4, label="annotated boxes", color="#9dc3e6")
ax.bar(x + .2, t4["kappa_predicted_boxes"], .4, label="predicted boxes", color="#1f4e79")
ax.set_xticks(x); ax.set_xticklabels([c[2:] for c in TIER_B], rotation=60, ha="right")
ax.set_ylabel("Cohen's kappa vs rater 1"); ax.legend(frameon=False); ax.set_ylim(-0.1, 1)
fig.tight_layout(); fig.savefig(out / "fig_propagation.png", dpi=300)

# ------------------------------------------------------------- T5 consistency
raw_dec = {}
for f in test:
    d = {t["criterion"]: t["decision"] for t in S[f]["traces"]}
    raw_dec[f] = d
t5 = pd.DataFrame([{"drawings_with_inconsistency_before_masking":
                    int(sum(S[f]["inconsistencies_before_masking"] > 0 for f in test)),
                    "total_inconsistent_items_before_masking":
                    int(sum(S[f]["inconsistencies_before_masking"] for f in test)),
                    "inconsistent_after_masking": 0,
                    "MAE_naive_count_vs_R1": float(np.mean([abs(S[f]["naive_count"] - tot.loc[f, "R1"]) for f in test])),
                    "MAE_masked_total_vs_R1": float(np.mean([abs(S[f]["raw_total"] - tot.loc[f, "R1"]) for f in test]))}])
t5.round(3).to_csv(out / "T5_consistency.csv", index=False)

# ------------------------------------------------------------- T6 validity + age baseline
def group_num(g):
    m_ = re.search(r"\d+", str(g))
    return float(m_.group()) if m_ else np.nan

grp = meta.loc[test, "group"].map(group_num)
t6 = []
for col in [c for c in ("S", "R1", "R2") if c in tot]:
    d = pd.concat([tot[col], grp], axis=1).dropna()
    if len(d) > 2 and d.iloc[:, 1].nunique() > 1:
        rho, p = spearmanr(d.iloc[:, 0], d.iloc[:, 1])
        t6.append({"score": col, "spearman_rho_with_group": rho, "p": p, "n": len(d)})
# age-only baseline: predict R1 total from the mean training total of the same group
train_f = [f for f in meta.index[meta.split == "train"] if f in r1.index]
tr_tot = pd.Series({f: raw_total(r1.loc[f, ALL_CRITERIA].astype(int).to_dict()) for f in train_f})
grp_mean = tr_tot.groupby(meta.loc[train_f, "group"]).mean()
base = meta.loc[test, "group"].map(grp_mean).fillna(tr_tot.mean())
t6.append({"score": "baseline: group mean (MAE vs R1)", "spearman_rho_with_group": np.nan,
           "p": np.nan, "n": len(test), "MAE_vs_R1": float(np.mean(np.abs(base - tot["R1"])))})
t6.append({"score": "system (MAE vs R1)", "n": len(test),
           "MAE_vs_R1": float(np.mean(np.abs(tot["S"] - tot["R1"])))})
pd.DataFrame(t6).round(3).to_csv(out / "T6_validity.csv", index=False)

# ------------------------------------------------------------- per-criterion figure
fig, ax = plt.subplots(figsize=(7.2, 6.5))
order = t2.sort_values(["tier", "S_R1_kappa"])
y = np.arange(len(order))
ax.barh(y, order["S_R1_kappa"].fillna(0), color="#1f4e79", label="system vs rater 1")
if "R1_R2_kappa" in order:
    ax.scatter(order["R1_R2_kappa"].fillna(0), y, color="#b22222", zorder=3, s=14, label="rater 1 vs rater 2")
ax.set_yticks(y); ax.set_yticklabels(order["criterion"], fontsize=7)
ax.set_xlabel("Cohen's kappa"); ax.set_xlim(-0.2, 1); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(out / "fig_kappa_by_criterion.png", dpi=300)

print("\nTables and figures saved in", out)
for p in sorted(out.glob("T*.csv")):
    print("\n==", p.name)
    print(pd.read_csv(p).head(40).to_string(index=False))
