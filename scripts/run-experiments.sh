#!/usr/bin/env bash
# Reproduces the experiments of the report. Every configuration is trained on several stratified
# random splits and the validation metrics are averaged; results go to reports/experiments/.
# Independent experiments run concurrently to use every core.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
out="${root}/reports/experiments"
classes="${root}/build/classes"
splits="${SPLITS:-4}"
work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
mkdir -p "${out}"

# experiment OUTPUT [OPTIONS...]: runs the experiment command and writes its CSV to OUTPUT.
experiment() {
  local output="$1"
  shift
  java -cp "${classes}" pt.ualg.ia.perceptron.cli.Main experiment \
    --splits "${splits}" --output "${output}" "$@" > /dev/null
}

# Trains the final configuration once per value of an option; each row is prefixed by the value.
sweep() {
  local name="$1" file="$2" option="$3"
  shift 3
  local result="${work}/${file}" tmp="${work}/${file}.tmp"
  echo "${name},pipeline,loss,validation_mse,augmented_accuracy,original_accuracy,mild_accuracy,best_epoch" \
    > "${result}"
  for value in "$@"; do
    if [[ "${option}" == "augmentation" ]]; then
      experiment "${tmp}" --pipelines despeckle+deskew --losses cross-entropy \
        --augment-geometry "${value}" --augment-noise "${value}"
    else
      experiment "${tmp}" --pipelines despeckle+deskew --losses cross-entropy "--${option}" "${value}"
    fi
    echo "${value},$(tail -n 1 "${tmp}")" >> "${result}"
  done
  mv "${result}" "${out}/${file}"
  echo "finished ${file}"
}

# Compares preprocessing pipelines and losses with the reference augmentation intensity.
preprocessing() {
  local pipelines=(none center deskew normalize median+deskew despeckle+deskew deskew+blur)
  local pids=()
  for i in "${!pipelines[@]}"; do
    experiment "${work}/pre-${i}.csv" --pipelines "${pipelines[$i]}" \
      --losses 'mse;cross-entropy' --augment-geometry 1 --augment-noise 1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "${pid}"
  done
  head -n 1 "${work}/pre-0.csv" > "${out}/preprocessing.csv"
  for i in "${!pipelines[@]}"; do
    tail -n +2 "${work}/pre-${i}.csv" >> "${out}/preprocessing.csv"
  done
  echo "finished preprocessing.csv"
}

pids=()
preprocessing & pids+=("$!")
sweep intensity augmentation.csv augmentation 0 0.7 1 1.3 1.6 2 & pids+=("$!")
sweep copies copies.csv copies 0 1 2 4 8 & pids+=("$!")
sweep learning_rate learning-rate.csv learning-rate 0.002 0.005 0.01 0.02 0.05 & pids+=("$!")
sweep l2 l2.csv l2 0 0.0001 0.001 0.01 & pids+=("$!")
for pid in "${pids[@]}"; do
  wait "${pid}"
done
echo "Results written to ${out}"
