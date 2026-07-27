#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/2] Pure Pursuit baseline: speed=4.0 m/s, lookahead=0.8 m"
python experiments/pure_pursuit_track_experiment.py \
  --speed-mode fixed \
  --speed 4.0 \
  --lookahead 0.8

echo "[2/2] LQR baseline: speed=4.0 m/s, Q=diag(10,3), R=3"
python experiments/lqr_track_experiment.py \
  --speed-mode fixed \
  --speed 4.0 \
  --q-lateral 10 \
  --q-heading 3 \
  --r-steering 3

echo "Baseline experiments finished. Results are under experiments/results/."
