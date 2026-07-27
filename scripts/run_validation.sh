#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/5] Compile core project files"
python -m py_compile \
  controllers/lqr_controller.py \
  models/bicycle_model.py \
  models/path_errors.py \
  models/error_state_model.py \
  experiments/pure_pursuit_track_experiment.py \
  experiments/lqr_track_experiment.py \
  experiments/noise_robustness_multiseed.py \
  experiments/delay_robustness_experiment.py \
  experiments/wheelbase_robustness_experiment.py

echo "[2/5] Validate kinematic bicycle model"
python experiments/bicycle_model_test.py

echo "[3/5] Validate path-error calculation"
python experiments/path_error_test.py

echo "[4/5] Validate discrete error-state model"
python experiments/error_state_model_test.py

echo "[5/5] Validate LQR convergence"
python experiments/lqr_convergence_test.py

echo "All core validations passed."
