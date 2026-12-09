#!/usr/bin/env bash
# Package only the model and reports produced by the current raw-pixel implementation.
set -euo pipefail

output="$PWD/$1"
jar="$2"
javadoc="$3"
temporary="$(mktemp -d "$PWD/build/submission.XXXXXX")"
trap 'rm -rf -- "$temporary"' EXIT

group="$temporary/PL1-G05"
mkdir -p "$group"/{models,report,reports/experiments,reports/figures,docs}
cp -R src config scripts data "$group/"
cp README.md Makefile Dockerfile compose.yaml .dockerignore "$group/"
cp docs/Problem4-Perceptron-1.pdf docs/class-diagram.drawio docs/class-diagram.pdf "$group/docs/"
cp reports/figures/*.png "$group/reports/figures/"
cp report/relatorio.tex report/references.bib report/build_tables.py "$group/report/"
cp report/relatorio.pdf "$group/"
cp models/model-raw.properties "$group/models/"
cp reports/{raw-history,raw-runs,holdout-history,holdout-runs}.csv reports/holdout-model.properties "$group/reports/"
cp reports/experiments/{raw,paired-stress,perturbations,cross-validation,cross-validation-runs,loss-comparison,averaging,sweeps,learning-curve}.csv \
  "$group/reports/experiments/"
cp -R reports/kaggle "$group/reports/"
cp -R "$javadoc" "$group/javadoc"
cp "$jar" "$group/perceptron.jar"
(cd "$temporary" && "${PYTHON:-python3}" -m zipfile -c delivery.zip PL1-G05)
mv -- "$temporary/delivery.zip" "$output"
printf 'Created %s\n' "$output"
