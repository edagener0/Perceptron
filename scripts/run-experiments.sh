#!/usr/bin/env bash
# Compare training recipes on the same five stratified splits.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
work="$(mktemp -d "$root/build/raw-experiments.XXXXXX")"
trap 'rm -rf -- "$work"' EXIT
output="reports/experiments"
mkdir -p "$output"
main=( "${JAVA:-java}" -cp build/classes pt.ualg.ia.perceptron.cli.Main )

experiment() {
  local name="$1"
  shift
  "${main[@]}" experiment \
    --splits 5 --split-seed 70 --output "$work/$name.csv" "$@" >&2
  printf '%s,%s\n' "$name" "$(tail -n 1 "$work/$name.csv" | tr -d '\r')"
}

paired_stress() {
  local profile="$1"
  local split
  for split in {70..74}; do
    "${main[@]}" train --augment-profile "$profile" --split-seed "$split" --seed "$split" --runs 1 \
      --model "$work/model.properties" --history "$work/history.csv" --runs-report "$work/runs.csv" >&2
    "${main[@]}" stress --model "$work/model.properties" --split-seed "$split" --seed "$((split + 772))" \
      | tr -d '\r' | awk -v profile="$profile" -v seed="$split" 'NR > 1 {print profile "," seed "," $0}'
  done
}

{
  printf 'profile,loss,validation_mse,augmented_accuracy,original_accuracy,mild_accuracy,best_epoch\n'
  experiment baseline --augment-profile fixed --copies 0 --learning-rate 0.02 --l2 0.001 --averaging 0 \
    --max-epochs 55 --patience 14
  experiment standard --augment-profile fixed --copies 4 --learning-rate 0.01 --l2 0.001 --averaging 0 \
    --augment-geometry 1 --augment-noise 1 --max-epochs 55 --patience 14
  experiment selected --augment-profile fixed
  experiment extended --augment-profile fixed --max-epochs 180 --patience 45
  experiment mixed
  experiment shift-focused --augment-profile shift-focused
  experiment mse --losses mse --learning-rate 0.055
} > "$work/raw.csv"

{
  printf 'profile,split_seed,perturbation,images,correct,accuracy,three_as_eight,eight_as_three\n'
  paired_stress mixed
  paired_stress shift-focused
} > "$work/paired-stress.csv"

"${main[@]}" stress --copies 12 | tr -d '\r' > "$work/perturbations.csv"
mv -- "$work/"{raw,paired-stress,perturbations}.csv "$output/"
