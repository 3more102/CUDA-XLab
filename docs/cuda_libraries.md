# NVIDIA CUDA Libraries in CUDA-XLab

## cuBLAS

Matrix multiplication includes a cuBLAS SGEMM reference. Tensor-core experiments also use `cublasGemmEx` for TF32 and BF16-capable paths on Ampere-or-newer devices.

## cuFFT

The `fft` command creates a batched C2C 1D plan and measures forward transforms with CUDA events.

## cuRAND

Monte Carlo π uses Philox per-thread random state in a CUDA kernel and compares the estimate with a CPU RNG baseline and π.

## CUB

Prefix scan supports CUB `DeviceScan` as the high-performance reference alongside a simple iterative parallel baseline.

## Thrust

The advanced Thrust experiment runs transform, exclusive scan, reduction, and sort operations on device vectors.

Library references are included to demonstrate when a mature NVIDIA primitive is a better performance baseline than a custom kernel.
