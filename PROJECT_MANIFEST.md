# CUDA-XLab Project Manifest

## Core framework

- Optional CUDA detection with host-only fallback
- Single `cuda_xlab` command-line executable
- CUDA error checking and RAII device buffers
- CPU and CUDA event timers
- numerical validation
- benchmark CSV/JSON output
- host CTest suite
- CUDA smoke CTest suite when CUDA is built

## Algorithms

- device query
- vector addition, including pinned multi-stream overlap
- matrix addition with configurable 2D block shape
- matrix multiplication: naive, tiled, cuBLAS
- reduction optimization progression
- inclusive/exclusive scan: naive and CUB
- histogram: global and shared atomics
- 2D convolution: naive, constant filter, shared tiled
- image pipeline
- Monte Carlo π
- N-body: global and shared tiled
- neural inference kernels
- cuFFT

## Advanced CUDA

- pageable/pinned/managed/zero-copy/D2D memory study
- coalescing
- shared-memory bank conflicts
- branch divergence
- streams
- Unified Memory prefetch
- CUDA events
- CUDA Graphs
- warp shuffle/ballot
- Cooperative Groups
- atomicAdd/Max/Min/CAS
- Thrust
- Tensor Cores: FP16 WMMA, TF32 and BF16 cuBLAS paths where supported
- multi-GPU peer copy
- occupancy/register/shared-memory experiments
- roofline-style analysis helper

## Tooling

- CMake + Makefile wrapper
- build/test/benchmark/profile shell scripts
- benchmark repeat/sweep script
- Nsight Systems and Nsight Compute workflows
- Python parser, comparison, plotting, roofline, report generation
- GitHub Actions host-only CI
- documentation and measured-report policy
