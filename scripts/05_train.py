"""Step 5: train the detector and the quality head together (Sections 3.4.2-3.4.3).

Loss = L_detection (RPN + class-weighted RoI loss) + lambda * L_quality (weighted BCE).
The checkpoint with the best validation AP50 is kept as runs/<name>/best.pt.

Usage:  python scripts/05_train.py --config configs/default.yaml --name run1
"""
import argparse, json, sys, time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.data import DAPDataset, collate, load_checklist, load_coco
from dapscore.metrics import coco_map
from dapscore.model import DAPScorer, quality_loss, set_class_weights
from dapscore.pipeline import load_cfg
from dapscore.schema import DETECTOR_CLASSES, ID_TO_CLASS, TIER_C

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--name", default="run1")
ap.add_argument("--epochs", type=int, help="override the config")
ap.add_argument("--limit", type=int, default=0, help="use only N training images (debugging)")
args = ap.parse_args()
cfg = load_cfg(args.config)
tc = cfg["train"]
epochs = args.epochs or tc["epochs"]
torch.manual_seed(cfg["seed"])
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", dev)

meta = pd.read_csv(Path(cfg["work_dir"]) / "metadata.csv")
coco = load_coco(cfg["coco_json"])
chk = load_checklist(cfg["checklist_r1"])
# use only drawings that have boxes AND a complete checklist row (matters during staged annotation)
complete = set(chk.index[chk[TIER_C].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)])
ready = lambda f: f in complete and len(coco.get(f, [])) > 0
tr_files = [f for f in meta.loc[meta.split == "train", "file_name"] if ready(f)]
va_files = [f for f in meta.loc[meta.split == "val", "file_name"] if ready(f)]
if not va_files:  # preliminary round: no validation drawings annotated yet
    va_files = tr_files[-max(1, len(tr_files) // 5):]
    tr_files = tr_files[:len(tr_files) - len(va_files)]
    print("No annotated validation drawings yet: holding out 20 % of the annotated training drawings.")
if args.limit:
    tr_files = tr_files[:args.limit]
print(f"train {len(tr_files)}  val {len(va_files)}")

# class weights and Tier C positive weights from the TRAINING split only
if tc["class_weighted_loss"]:
    set_class_weights(Counter(a["label"] for f in tr_files for a in coco[f]))
pos = chk.loc[tr_files, TIER_C].astype(float).mean().clip(0.02, 0.98)
pos_weight = torch.tensor(((1 - pos) / pos).values, dtype=torch.float32, device=dev)

tr = DAPDataset(cfg["image_dir"], tr_files, coco, chk, cfg["augment"], cfg["seed"])
va = DAPDataset(cfg["image_dir"], va_files, coco, chk, None)
tl = torch.utils.data.DataLoader(tr, tc["batch_size"], shuffle=True, collate_fn=collate,
                                 num_workers=tc["num_workers"])
vl = torch.utils.data.DataLoader(va, tc["batch_size"], shuffle=False, collate_fn=collate,
                                 num_workers=tc["num_workers"])

model = DAPScorer(init=tc["init"], image_size=cfg["long_edge"]).to(dev)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.SGD(params, lr=tc["lr"], momentum=0.9, weight_decay=tc["weight_decay"])
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=epochs * max(len(tl), 1),
                                            pct_start=0.1)
use_amp = tc["amp"] and dev == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

out = Path(cfg["runs_dir"]) / args.name
out.mkdir(parents=True, exist_ok=True)
history, best = [], -1.0


@torch.no_grad()
def validate():
    model.eval()
    preds, gts, qloss, n = {}, {}, 0.0, 0
    for imgs, targets, q, names in vl:
        dets, logits = model([i.to(dev) for i in imgs])
        qloss += quality_loss(logits, q.to(dev), pos_weight).item() * len(imgs)
        n += len(imgs)
        for name, d in zip(names, dets):
            preds[name] = [{"label": ID_TO_CLASS[int(l)], "box": b.tolist(), "score": float(s)}
                           for b, l, s in zip(d["boxes"].cpu(), d["labels"].cpu(), d["scores"].cpu())]
            gts[name] = coco[name]
    m = coco_map(preds, gts, DETECTOR_CLASSES)
    return m["AP50"], m["mAP"], qloss / max(n, 1)


for ep in range(1, epochs + 1):
    model.train()
    t0, run = time.time(), Counter()
    for imgs, targets, q, _ in tl:
        imgs = [i.to(dev) for i in imgs]
        targets = [{k: v.to(dev) for k, v in t.items()} for t in targets]
        with torch.autocast(device_type="cuda", enabled=use_amp):
            losses, logits = model(imgs, targets)
            l_det = sum(losses.values())
            l_q = quality_loss(logits.float(), q.to(dev), pos_weight)
            loss = l_det + tc["quality_loss_weight"] * l_q
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run["det"] += l_det.item(); run["q"] += l_q.item(); run["n"] += 1
    ap50, mAP, vq = validate()
    rec = {"epoch": ep, "train_det_loss": run["det"] / run["n"], "train_q_loss": run["q"] / run["n"],
           "val_AP50": ap50, "val_mAP": mAP, "val_q_loss": vq, "sec": round(time.time() - t0)}
    history.append(rec)
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}))
    ck = {"model": model.state_dict(), "epoch": ep, "image_size": cfg["long_edge"], "val_AP50": ap50}
    torch.save(ck, out / "last.pt")
    if ap50 > best:
        best = ap50
        torch.save(ck, out / "best.pt")

pd.DataFrame(history).to_csv(out / "history.csv", index=False)
print(f"Done. Best val AP50 = {best:.3f}. Checkpoint: {out / 'best.pt'}")
