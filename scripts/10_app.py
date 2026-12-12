"""Step 10: clinician review app, used for the usage study (Section 4.5).

Each participant scores a fixed list of test drawings, half without help
("manual") and half with the system's output ("assisted"). In assisted mode
the boxes, the rule traces and the system's ticks are shown, and every tick
can be changed (an override). Every submission is logged with its duration.

Usage:
  python scripts/10_app.py --config configs/calibrated.yaml --run runs/run1 \
         --study data/study/study_plan.csv [--ckpt runs/run1/best.pt] [--share]

study_plan.csv columns: participant, order, file_name, condition  (manual / assisted)
Log: data/study/log.csv
"""
import argparse, json, sys, time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dapscore.pipeline import draw_boxes, load_cfg
from dapscore.schema import ALL_CRITERIA, TIER_C

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/calibrated.yaml")
ap.add_argument("--run", required=True)
ap.add_argument("--study", default="data/study/study_plan.csv")
ap.add_argument("--ckpt", help="optional: enables Grad-CAM maps for Tier C items")
ap.add_argument("--share", action="store_true", help="public link for remote participants")
ap.add_argument("--port", type=int, default=7860)
args = ap.parse_args()
cfg = load_cfg(args.config)
plan = pd.read_csv(args.study)
reports_dir = Path(args.run) / "eval" / "reports"
log_path = Path(args.study).parent / "log.csv"

model = None
if args.ckpt:
    import torch
    from dapscore.model import grad_cam
    from dapscore.pipeline import load_model, to_tensor
    model = load_model(args.ckpt, "cuda" if torch.cuda.is_available() else "cpu")

LABEL = {c: c.split("_", 1)[1].replace("_", " ") + f"  [{c[0]}]" for c in ALL_CRITERIA}
INV = {v: k for k, v in LABEL.items()}


def load_item(pid, idx):
    rows = plan[plan.participant.astype(str) == str(pid)].sort_values("order")
    if idx >= len(rows):
        return None
    return rows.iloc[idx]


def show(pid, idx):
    row = load_item(pid, idx)
    if row is None:
        return (None, "Finished. Thank you!", [], pd.DataFrame(), None, time.time(), "")
    grey = cv2.imread(str(Path(cfg["image_dir"]) / row.file_name), cv2.IMREAD_GRAYSCALE)
    header = f"Drawing {idx + 1} of {len(plan[plan.participant.astype(str) == str(pid)])}  |  mode: **{row.condition}**"
    if row.condition == "manual":
        return (grey, header, [], pd.DataFrame(), None, time.time(), "")
    rep = json.loads((reports_dir / row.file_name.replace(".png", ".json")).read_text())
    ticks = [LABEL[c] for c, v in rep["decisions"].items() if v == 1]
    tr = pd.DataFrame([{"criterion": LABEL[t["criterion"]], "credited": "yes" if t["final"] else "no",
                        "measured": t["measured"], "value": t["value"], "allowed": t["allowed"],
                        "note": "masked: prerequisite missing" if t["masked"] else ""}
                       for t in rep["traces"]])
    summary = f"System raw total: **{rep['raw_total']}** of {len(ALL_CRITERIA)} scored items"
    return (draw_boxes(grey, rep["detections"]), header + "\n\n" + summary, ticks, tr, None,
            time.time(), "")


def cam(pid, idx, item):
    row = load_item(pid, idx)
    if model is None or row is None or row.condition == "manual" or not item:
        return None
    grey = cv2.imread(str(Path(cfg["image_dir"]) / row.file_name), cv2.IMREAD_GRAYSCALE)
    m = grad_cam(model, to_tensor(grey, next(model.parameters()).device), TIER_C.index(item)).numpy()
    heat = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    base = cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB)
    return (0.55 * base + 0.45 * heat).astype(np.uint8)


def resume(pid):
    if not log_path.exists():
        return 0
    log = pd.read_csv(log_path)
    return int((log.participant.astype(str) == str(pid)).sum())


def submit(pid, idx, ticks, t0, comment):
    row = load_item(pid, idx)
    if row is None:
        return idx
    chosen = {INV[t] for t in ticks}
    rec = {"participant": pid, "order": int(row.order), "file_name": row.file_name,
           "condition": row.condition, "seconds": round(time.time() - t0, 1),
           "timestamp": pd.Timestamp.now().isoformat(), "comment": comment}
    rec.update({c: int(c in chosen) for c in ALL_CRITERIA})
    if row.condition == "assisted":
        rep = json.loads((reports_dir / row.file_name.replace(".png", ".json")).read_text())
        rec["overrides"] = sum(int(rec[c] != rep["decisions"][c]) for c in ALL_CRITERIA)
        rec["system_total"] = rep["raw_total"]
    pd.DataFrame([rec]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
    return idx + 1


with gr.Blocks(title="DAP scoring review") as demo:
    gr.Markdown("### Draw-A-Person scoring: review tool (research prototype, not a medical device)")
    with gr.Row():
        pid = gr.Textbox(label="Participant ID", scale=1)
        start = gr.Button("Start / resume", scale=1)
    idx, t0 = gr.State(0), gr.State(0.0)
    header = gr.Markdown()
    with gr.Row():
        img = gr.Image(label="Drawing", type="numpy", height=560)
        with gr.Column():
            ticks = gr.CheckboxGroup(choices=[LABEL[c] for c in ALL_CRITERIA],
                                     label="Credited items (tick = credit)")
            comment = gr.Textbox(label="Comment (optional)")
            nxt = gr.Button("Submit and next", variant="primary")
    traces = gr.Dataframe(label="Evidence: rule trace per criterion", wrap=True)
    with gr.Row():
        item = gr.Dropdown(TIER_C, label="Grad-CAM for quality item")
        camimg = gr.Image(label="Grad-CAM", height=360)
    outs = [img, header, ticks, traces, camimg, t0, comment]
    start.click(resume, pid, idx).then(show, [pid, idx], outs)
    nxt.click(submit, [pid, idx, ticks, t0, comment], idx).then(show, [pid, idx], outs)
    item.change(cam, [pid, idx, item], camimg)

if __name__ == "__main__":
    log_path.parent.mkdir(parents=True, exist_ok=True)
    demo.launch(server_port=args.port, share=args.share)
