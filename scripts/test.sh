#!/usr/bin/env bash
set -euo pipefail
"$(dirname "$0")/build.sh"
ctest --test-dir build --output-on-failure
if command -v nvcc >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1; then
  ./build/cuda_xlab device-info
else
  echo "[CUDA-XLab] CUDA runtime smoke test skipped: nvcc/nvidia-smi not both available."
fi
