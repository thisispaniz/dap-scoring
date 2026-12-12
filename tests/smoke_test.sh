#!/usr/bin/env bash
# Runs every step on the synthetic corpus. Usage: bash tests/smoke_test.sh
set -euo pipefail
C=synthetic/config.yaml
python scripts/01_inventory.py --config $C
python scripts/02_preprocess.py --config $C
python scripts/04_check_annotations.py --config $C
python scripts/05_train.py --config $C --name smoke --limit 12
python scripts/06_predict.py --config $C --ckpt synthetic/runs/smoke/best.pt --split val
python scripts/06_predict.py --config $C --ckpt synthetic/runs/smoke/best.pt --split test
python scripts/07_calibrate.py --config $C --run synthetic/runs/smoke --out synthetic/calibrated.yaml
python scripts/08_evaluate.py --config synthetic/calibrated.yaml --run synthetic/runs/smoke
python scripts/09_gradcam_sanity.py --config synthetic/calibrated.yaml --ckpt synthetic/runs/smoke/best.pt --n 3
python scripts/11_user_study.py plan --config synthetic/calibrated.yaml --participants 6 --drawings 10 --study_dir synthetic/study
echo "SMOKE TEST PASSED"
