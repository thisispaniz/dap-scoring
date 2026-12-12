# dap-scoring

Automated Goodenough-Harris Draw-A-Person scoring: Faster R-CNN detector + geometric
rule engine + quality head, with an evidence record and a clinician review app.
Companion code for Chapter 4. Follow the step-by-step implementation guide.

Quick check that everything runs (5 minutes, CPU, synthetic data, numbers are meaningless):

    pip install -r requirements.txt
    python tests/make_synthetic.py --out synthetic --n 96 --size 512
    bash tests/smoke_test.sh

Real pipeline: scripts/01 ... scripts/11, configured by configs/default.yaml.
