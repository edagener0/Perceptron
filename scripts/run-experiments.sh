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
    "${main[@]}" train --loss cross-entropy --augment-profile "$profile" --split-seed "$split" \
      --seed "$split" --members 1 --holdout 0.2 \
      --model "$work/model.properties" --history "$work/history.csv" --runs-report "$work/runs.csv" >&2
    "${main[@]}" stress --model "$work/model.properties" --split-seed "$split" --seed "$((split + 772))" \
      | tr -d '\r' | awk -v profile="$profile" -v seed="$split" 'NR > 1 {print profile "," seed "," $0}'
  done
}

cross_validation() {
  local profile="$1"
  local seed="$2"
  local folds="$3"
  shift 3
  "${main[@]}" cross-validate --split-seed "$seed" --folds "$folds" --train-fraction 0.9 "$@" \
    | tr -d '\r' | awk -v profile="$profile" -v seed="$seed" -v folds="$folds" \
      'NR > 1 {print profile "," seed "," folds "," $0}'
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

# The saved model uses every image, so robustness is measured on the same recipe trained with the
# stress command's 20% held out.
"${main[@]}" train --members 64 --holdout 0.2 --model "$work/holdout.properties" \
  --history "$work/holdout-history.csv" --runs-report "$work/holdout-runs.csv" >&2
"${main[@]}" stress --model "$work/holdout.properties" --copies 12 | tr -d '\r' \
  > "$work/perturbations.csv"

{
  printf 'profile,split_seed,folds,fold,original_correct,original_count,original_accuracy,mild_correct,mild_count,mild_accuracy,standard_correct,standard_count,standard_accuracy\n'
  cross_validation mixed 201 5 --loss cross-entropy
  cross_validation mse 201 5 --loss mse --learning-rate 0.055
  cross_validation gentle 201 5 --loss cross-entropy --augment-profile fixed \
    --augment-geometry 0.55 --augment-noise 0.55
  cross_validation lighter-average 201 5 --loss cross-entropy --augment-profile fixed --augment-geometry 0.67 \
    --augment-noise 0.61 --averaging 0.994 --l2 0.00015
  cross_validation shift 201 5 --loss cross-entropy --augment-profile shift-focused
  cross_validation mixed 202 10 --loss cross-entropy
  cross_validation mse 202 10 --loss mse --learning-rate 0.055
  cross_validation smooth-accuracy 201 5 --loss smooth-accuracy --learning-rate 0.03
  cross_validation smooth-accuracy 202 10 --loss smooth-accuracy --learning-rate 0.03
} > "$work/cross-validation.csv"

# Squared error against the smooth accuracy loss on four fold assignments.
{
  printf 'profile,split_seed,folds,fold,original_correct,original_count,original_accuracy,mild_correct,mild_count,mild_accuracy,standard_correct,standard_count,standard_accuracy\n'
  for seed in 201 202 203 204; do
    cross_validation mse "$seed" 5 --loss mse --learning-rate 0.055 | grep ',total,'
    cross_validation smooth-accuracy "$seed" 5 --loss smooth-accuracy --learning-rate 0.03 \
      | grep ',total,'
  done
} > "$work/loss-comparison.csv"
# One perceptron against the mean of sixteen, each with its own internal split, per fold.
{
  printf 'profile,split_seed,folds,fold,original_correct,original_count,original_accuracy,mild_correct,mild_count,mild_accuracy,standard_correct,standard_count,standard_accuracy\n'
  for seed in 201 202 203 204; do
    cross_validation single "$seed" 5 | grep ',total,'
    cross_validation average-16 "$seed" 5 --members 16 | grep ',total,'
  done
} > "$work/averaging.csv"
mv -- "$work/"{raw,paired-stress,perturbations,cross-validation,loss-comparison,averaging}.csv \
  "$output/"
