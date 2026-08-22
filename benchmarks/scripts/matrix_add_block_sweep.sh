#!/usr/bin/env bash
set -euo pipefail
mkdir -p benchmarks/results
for shape in 8x8 16x16 32x8 32x16 32x32; do
  bx="${shape%x*}"; by="${shape#*x}"
  ./build/cuda_xlab matrix-add --rows "${ROWS:-4096}" --cols "${COLS:-4096}" --block-x "$bx" --block-y "$by" --iterations "${ITERATIONS:-20}" --output "benchmarks/results/matrix_add_${shape}.csv"
done
