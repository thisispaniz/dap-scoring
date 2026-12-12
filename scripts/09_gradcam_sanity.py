"""Step 9: is Grad-CAM faithful? Model-parameter randomisation test
(Adebayo et al., 2018). If a map barely changes when the trained weights of the
quality head and the top backbone block are replaced by random ones, the map is
not explaining the model and must not be shown to clinicians as evidence.

Usage:  python scripts/09_gradcam_sanity.py --config configs/calibrated.yaml --ckpt runs/run1/best.pt --n 40
Output: <run>/eval/T7_gradcam_sanity.csv, <run>/eval/fig_gradcam_examples.png
"""
import argparse, copy, sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.model import grad_cam
from dapscore.pipeline import load_cfg, load_model, to_tensor
from dapscore.schema import TIER_C

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/calibrated.yaml")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--n", type=int, default=40)
args = ap.parse_args()
cfg = load_cfg(args.config)
dev = "cuda" if torch.cuda.is_available() else "cpu"
trained = load_model(args.ckpt, dev)
rand = copy.deepcopy(trained)
torch.manual_seed(0)
for mod in [rand.quality, rand.det.backbone.body.layer4, rand.det.backbone.fpn]:
    for p in mod.modules():
        if hasattr(p, "reset_parameters"):
            p.reset_parameters()

meta = pd.read_csv(Path(cfg["work_dir"]) / "metadata.csv")
files = meta.loc[meta.split == "test", "file_name"].tolist()[:args.n]
rows, examples = [], []
for f in files:
    img = to_tensor(cv2.imread(str(Path(cfg["image_dir"]) / f), cv2.IMREAD_GRAYSCALE), dev)
    for i, c in enumerate(TIER_C):
        a = grad_cam(trained, img, i).numpy()
        b = grad_cam(rand, img, i).numpy()
        sa, sb = cv2.resize(a, (64, 64)).ravel(), cv2.resize(b, (64, 64)).ravel()
        rho = spearmanr(sa, sb).correlation if sa.std() > 0 and sb.std() > 0 else np.nan
        rows.append({"file_name": f, "criterion": c, "spearman_trained_vs_random": rho})
        if len(examples) < 3 and i == len(TIER_C) - 1:
            examples.append((img[0].cpu().numpy(), a, b, c))
df = pd.DataFrame(rows)
summ = df.groupby("criterion")["spearman_trained_vs_random"].agg(["median", "mean", "std", "count"])
out = Path(args.ckpt).parent / "eval"
out.mkdir(exist_ok=True, parents=True)
summ.round(3).to_csv(out / "T7_gradcam_sanity.csv")
print(summ.round(3).to_string())
print("\nLow similarity (e.g. median rho < 0.3) = map depends on the learned weights (passes).")

fig, axes = plt.subplots(len(examples), 3, figsize=(7, 2.4 * len(examples)), squeeze=False)
for r, (im, a, b, c) in enumerate(examples):
    for ax, overlay, title in zip(axes[r], (None, a, b), ("drawing", f"Grad-CAM ({c[2:]})", "randomised model")):
        ax.imshow(im, cmap="gray")
        if overlay is not None:
            ax.imshow(overlay, cmap="jet", alpha=.45)
        ax.set_title(title, fontsize=8); ax.axis("off")
fig.tight_layout(); fig.savefig(out / "fig_gradcam_examples.png", dpi=300)
