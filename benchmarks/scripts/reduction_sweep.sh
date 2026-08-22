#!/usr/bin/env bash
set -euo pipefail
mkdir -p benchmarks/results
for impl in interleaved sequential shared first-add warp shuffle; do
  ./build/cuda_xlab reduction --size "${SIZE:-16777216}" --block-size "${BLOCK:-256}" --iterations "${ITERATIONS:-20}" --impl "$impl" --output "benchmarks/results/reduction_${impl}.csv"
done
