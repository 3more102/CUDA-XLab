#!/usr/bin/env bash
set -euo pipefail
mkdir -p benchmarks/results
for impl in naive constant tiled; do
  ./build/cuda_xlab convolution --width "${WIDTH:-2048}" --height "${HEIGHT:-2048}" --radius "${RADIUS:-1}" --impl "$impl" --output "benchmarks/results/convolution_${impl}.csv"
done
