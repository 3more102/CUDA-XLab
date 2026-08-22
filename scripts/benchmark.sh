#!/usr/bin/env bash
set -euo pipefail
mkdir -p benchmarks/results
if [[ ! -x build/cuda_xlab ]]; then ./scripts/build.sh; fi
./build/cuda_xlab device-info
for n in 1048576 4194304 16777216; do
  ./build/cuda_xlab vector-add --size "$n" --iterations 20 --output "benchmarks/results/vector_${n}.csv"
done
for n in 512 1024 2048; do
  ./build/cuda_xlab matmul --m "$n" --n "$n" --k "$n" --tile 16 --impl tiled --output "benchmarks/results/matmul_tiled_${n}.csv"
  ./build/cuda_xlab matmul --m "$n" --n "$n" --k "$n" --impl cublas --output "benchmarks/results/matmul_cublas_${n}.csv"
done
