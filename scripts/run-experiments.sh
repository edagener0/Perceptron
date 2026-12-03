#!/usr/bin/env bash
# Reproduce the final model comparison on five stratified 80/20 splits.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
java -cp build/classes pt.ualg.ia.perceptron.cli.Main experiment \
  --pipelines 'none;shape-grid' --losses cross-entropy --splits 5 --split-seed 70 \
  --copies 2 --max-epochs 50 --patience 12 --learning-rate 0.08 \
  --augment-geometry 1 --augment-noise 1 --output reports/experiments/shape.csv
