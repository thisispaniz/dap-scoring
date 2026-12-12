@echo off
REM Windows version of smoke_test.sh. Usage (inside dap-scoring): tests\smoke_test.bat
set C=synthetic/config.yaml
python tests/make_synthetic.py --out synthetic --n 96 --size 512 || goto :fail
python scripts/01_inventory.py --config %C% || goto :fail
python scripts/02_preprocess.py --config %C% || goto :fail
python scripts/04_check_annotations.py --config %C% || goto :fail
python scripts/05_train.py --config %C% --name smoke --limit 12 || goto :fail
python scripts/06_predict.py --config %C% --ckpt synthetic/runs/smoke/best.pt --split val || goto :fail
python scripts/06_predict.py --config %C% --ckpt synthetic/runs/smoke/best.pt --split test || goto :fail
python scripts/07_calibrate.py --config %C% --run synthetic/runs/smoke --out synthetic/calibrated.yaml || goto :fail
python scripts/08_evaluate.py --config synthetic/calibrated.yaml --run synthetic/runs/smoke || goto :fail
python scripts/09_gradcam_sanity.py --config synthetic/calibrated.yaml --ckpt synthetic/runs/smoke/best.pt --n 3 || goto :fail
python scripts/11_user_study.py plan --config synthetic/calibrated.yaml --participants 6 --drawings 10 --study_dir synthetic/study || goto :fail
echo SMOKE TEST PASSED
goto :eof
:fail
echo SMOKE TEST FAILED at the step above. Copy the error message.
