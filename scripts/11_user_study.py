"""Step 11: plan and analyse the usage study (Section 4.5).

  plan:    python scripts/11_user_study.py plan --participants 6 --drawings 20
           -> data/study/study_plan.csv (counterbalanced: each drawing is scored
              manually by half the participants and assisted by the other half)
  analyse: python scripts/11_user_study.py analyse
           needs data/study/log.csv (written by the app) and data/study/sus.csv
           (columns: participant, q1..q10, answers 1-5)
           -> data/study/T8_usage.csv, T9_sus.csv, fig_usage.png
"""
import argparse, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.aggregate import raw_total
from dapscore.data import load_checklist
from dapscore.metrics import kappa
from dapscore.pipeline import load_cfg
from dapscore.schema import ALL_CRITERIA

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["plan", "analyse"])
ap.add_argument("--config", default="configs/calibrated.yaml")
ap.add_argument("--participants", type=int, default=6)
ap.add_argument("--drawings", type=int, default=20)
ap.add_argument("--study_dir", default="data/study")
args = ap.parse_args()
cfg = load_cfg(args.config)
sd = Path(args.study_dir); sd.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(cfg["seed"])

if args.mode == "plan":
    meta = pd.read_csv(Path(cfg["work_dir"]) / "metadata.csv")
    test = meta[meta.split == "test"]
    # spread the chosen drawings across age groups
    pick = (test.groupby("group", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), int(np.ceil(args.drawings / test.group.nunique()))),
                                          random_state=cfg["seed"])))
    files = pick.sample(frac=1, random_state=cfg["seed"])["file_name"].tolist()[:args.drawings]
    half_a, half_b = files[: len(files) // 2], files[len(files) // 2:]
    rows = []
    for p in range(1, args.participants + 1):
        pid = f"P{p:02d}"
        manual, assisted = (half_a, half_b) if p % 2 else (half_b, half_a)
        # block order is counterbalanced too: participants 2-3, 6-7 ... start assisted
        blocks = [("manual", manual), ("assisted", assisted)]
        if (p // 2) % 2:
            blocks.reverse()
        order = 0
        for cond, fs in blocks:
            for f in rng.permutation(fs):
                rows.append({"participant": pid, "order": order, "file_name": f, "condition": cond})
                order += 1
    pd.DataFrame(rows).to_csv(sd / "study_plan.csv", index=False)
    print(f"Plan for {args.participants} participants x {len(files)} drawings -> {sd / 'study_plan.csv'}")
    sys.exit()

# ---------------------------------------------------------------- analyse
log = pd.read_csv(sd / "log.csv")
r1 = load_checklist(cfg["checklist_r1"])
log["R1_total"] = [raw_total(r1.loc[f, ALL_CRITERIA].astype(int).to_dict()) for f in log.file_name]
log["total"] = log[ALL_CRITERIA].sum(axis=1)
log["abs_err"] = (log["total"] - log["R1_total"]).abs()
log["item_agree"] = [np.mean([log.loc[i, c] == int(r1.loc[f, c]) for c in ALL_CRITERIA])
                     for i, f in zip(log.index, log.file_name)]

per = log.groupby(["participant", "condition"]).agg(seconds=("seconds", "median"),
                                                     abs_err=("abs_err", "mean"),
                                                     item_agree=("item_agree", "mean")).unstack()
rows = []
for m in ["seconds", "abs_err", "item_agree"]:
    a, b = per[(m, "manual")], per[(m, "assisted")]
    ok = a.notna() & b.notna()
    p = wilcoxon(a[ok], b[ok]).pvalue if ok.sum() >= 5 else np.nan
    rows.append({"measure": m, "manual_median": a.median(), "assisted_median": b.median(), "wilcoxon_p": p,
                 "n_participants": int(ok.sum())})
ass = log[log.condition == "assisted"]
if len(ass):
    rows.append({"measure": "overrides per drawing (assisted)", "assisted_median": ass["overrides"].median()})
    # were overrides corrections? compare system vs participant agreement with R1
    corr = wrong = 0
    import json
    rep_dir = Path(cfg["runs_dir"])
    for _, r in ass.iterrows():
        rp = next(rep_dir.glob(f"*/eval/reports/{r.file_name.replace('.png', '.json')}"), None)
        if rp is None:
            continue
        sysd = json.loads(rp.read_text())["decisions"]
        for c in ALL_CRITERIA:
            if r[c] != sysd[c]:
                corr += int(r[c] == int(r1.loc[r.file_name, c]))
                wrong += int(r[c] != int(r1.loc[r.file_name, c]))
    rows.append({"measure": "overrides that moved toward rater 1", "assisted_median": corr})
    rows.append({"measure": "overrides that moved away from rater 1", "assisted_median": wrong})
pd.DataFrame(rows).round(3).to_csv(sd / "T8_usage.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))

sus_p = sd / "sus.csv"
if sus_p.exists():
    s = pd.read_csv(sus_p)
    odd = sum(s[f"q{i}"] - 1 for i in (1, 3, 5, 7, 9))
    even = sum(5 - s[f"q{i}"] for i in (2, 4, 6, 8, 10))
    s["SUS"] = (odd + even) * 2.5
    s[["participant", "SUS"]].to_csv(sd / "T9_sus.csv", index=False)
    print(f"\nSUS: mean {s.SUS.mean():.1f}, SD {s.SUS.std():.1f}, range {s.SUS.min()}-{s.SUS.max()}")

fig, axes = plt.subplots(1, 2, figsize=(7, 3))
for ax, m, lab in zip(axes, ["seconds", "abs_err"], ["median seconds per drawing", "mean |total - rater 1|"]):
    for pid in per.index:
        ax.plot([0, 1], [per.loc[pid, (m, "manual")], per.loc[pid, (m, "assisted")]], "-o",
                color="#1f4e79", alpha=.6, ms=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["manual", "assisted"]); ax.set_ylabel(lab)
fig.tight_layout(); fig.savefig(sd / "fig_usage.png", dpi=300)
