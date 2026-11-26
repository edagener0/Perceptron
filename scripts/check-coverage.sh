#!/usr/bin/env bash
# Fails unless every class in a JaCoCo CSV report has 100% instruction, branch, line and method
# coverage.
set -euo pipefail

report="${1:?usage: check-coverage.sh jacoco.csv}"
awk -F, '
  NR == 1 { next }
  {
    classes++
    missed = $4 + $6 + $8 + $12
    if (missed > 0) {
      failed++
      printf "  %s.%s: %d instructions, %d branches, %d lines, %d methods missed\n", $2, $3, $4, $6, $8, $12
    }
  }
  END {
    if (classes == 0) { print "No classes found in coverage report"; exit 1 }
    if (failed > 0) { printf "Coverage below 100%% in %d of %d classes\n", failed, classes; exit 1 }
    printf "Coverage is 100%% in all %d classes\n", classes
  }' "${report}"
