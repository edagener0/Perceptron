#!/usr/bin/env bash
# Compare training recipes on the same five stratified splits.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
work="$(mktemp -d "$root/build/raw-experiments.XXXXXX")"
trap 'rm -rf -- "$work"' EXIT
output="reports/experiments/raw.csv"
mkdir -p "$(dirname "$output")"

experiment() {
  local name="$1"
  shift
  "${JAVA:-java}" -cp build/classes pt.ualg.ia.perceptron.cli.Main experiment \
    --splits 5 --split-seed 70 --output "$work/$name.csv" "$@" >&2
  printf '%s,%s\n' "$name" "$(tail -n 1 "$work/$name.csv")"
}

{
  printf 'profile,loss,validation_mse,augmented_accuracy,original_accuracy,mild_accuracy,best_epoch\n'
  experiment baseline --copies 0 --learning-rate 0.02 --l2 0.001 --averaging 0 \
    --max-epochs 55 --patience 14
  experiment standard --copies 4 --learning-rate 0.01 --l2 0.001 --averaging 0 \
    --augment-geometry 1 --augment-noise 1 --max-epochs 55 --patience 14
  experiment selected
  experiment extended --max-epochs 180 --patience 45
} > "$work/raw.csv"
mv -- "$work/raw.csv" "$output"
