#!/usr/bin/env bash
# Reproduces the experiments of the report. Every configuration is trained on several stratified
# random splits and the validation metrics are averaged; results go to reports/experiments/.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
out="${root}/reports/experiments"
classes="${root}/build/classes"
splits="${SPLITS:-4}"
mkdir -p "${out}"
tmp="$(mktemp)"
trap 'rm -f "${tmp}"' EXIT

experiment() {
  java -cp "${classes}" pt.ualg.ia.perceptron.cli.Main experiment \
    --splits "${splits}" --output "${tmp}" "$@" > /dev/null
}

# Trains the final configuration once per value of an option; each row is prefixed by the value.
sweep() {
  local name="$1" file="$2" option="$3"
  shift 3
  echo "${name},pipeline,loss,validation_mse,augmented_accuracy,original_accuracy,best_epoch" \
    > "${out}/${file}"
  for value in "$@"; do
    echo "${name} = ${value}"
    if [[ "${option}" == "augmentation" ]]; then
      experiment --pipelines deskew --losses cross-entropy \
        --augment-geometry "${value}" --augment-noise "${value}"
    else
      experiment --pipelines deskew --losses cross-entropy "--${option}" "${value}"
    fi
    echo "${value},$(tail -n 1 "${tmp}")" >> "${out}/${file}"
  done
}

echo "Preprocessing and loss function"
experiment --pipelines 'none;center;deskew;normalize;median+deskew;deskew+blur' \
  --losses 'mse;cross-entropy' --augment-geometry 1 --augment-noise 1
cp "${tmp}" "${out}/preprocessing.csv"

sweep intensity augmentation.csv augmentation 0 0.7 1 1.3 1.6 2
sweep copies copies.csv copies 0 1 2 4 8
sweep learning_rate learning-rate.csv learning-rate 0.002 0.005 0.01 0.02 0.05
sweep l2 l2.csv l2 0 0.0001 0.001 0.01
echo "Results written to ${out}"
