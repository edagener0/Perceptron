#!/usr/bin/env bash
# Package only the model and reports produced by the current raw-pixel implementation.
set -euo pipefail

output="$PWD/$1"
jar="$2"
javadoc="$3"
temporary="$(mktemp -d "$PWD/build/submission.XXXXXX")"
trap 'rm -rf -- "$temporary"' EXIT

group="$temporary/PL1-G08"
mkdir -p "$group"/{models,report,reports/experiments,docs}
cp -R src config scripts data "$group/"
cp README.md Makefile Dockerfile compose.yaml .dockerignore "$group/"
cp docs/Problem4-Perceptron-1.pdf "$group/docs/"
cp report/generate_report.py "$group/report/"
cp report/relatorio.pdf "$group/"
cp models/model-raw.properties models/model-holdout.properties "$group/models/"
cp reports/{raw-history,raw-runs,holdout-history,holdout-runs}.csv "$group/reports/"
cp reports/experiments/{raw,paired-stress,perturbations,cross-validation,cross-validation-runs,loss-comparison,averaging}.csv \
  "$group/reports/experiments/"
cp -R "$javadoc" "$group/javadoc"
cp "$jar" "$group/perceptron.jar"
(cd "$temporary" && "${PYTHON:-python3}" -m zipfile -c delivery.zip PL1-G08)
mv -- "$temporary/delivery.zip" "$output"
printf 'Created %s\n' "$output"
