# CUDA-XLab

**CUDA-XLab** is a professional CUDA C++ laboratory for learning, measuring, and optimizing GPU workloads with reproducible CPU references and explicit correctness checks.

> Status: host framework and CPU references are build-tested. CUDA sources are implemented but require a machine with an NVIDIA GPU, driver, and CUDA Toolkit for compilation/profiling. The project never fabricates benchmark results.

## Implemented workload families

- CUDA device/runtime inspection
- Vector addition with CPU reference and CUDA event timing
- Matrix multiplication: naive, shared-memory tiled, and cuBLAS SGEMM reference
- Parallel reduction: shared-memory and warp-shuffle variants
- Prefix scan using CUB with CPU inclusive/exclusive references
- Histogram: global-atomic and shared-memory privatized variants
- 2D convolution: global filter and constant-memory filter variants
- File-backed PGM image pipeline: Gaussian blur → Sobel → threshold
- Monte Carlo π using cuRAND Philox
- Shared-memory tiled N-body simulation
- Custom neural inference: dense + bias + ReLU + softmax
- cuFFT C2C transform benchmark
- Transfer benchmark: pageable H2D/D2H, pinned H2D/D2H, and D2D
- Advanced demos: streams, Unified Memory prefetch, warp primitives, atomics, CUDA Graphs
- Architecture experiments: coalescing, shared-memory bank conflicts, branch divergence, Cooperative Groups
- Thrust transform/scan/reduce/sort exercise
- Tensor Core paths: WMMA FP16 plus Ampere-or-newer TF32/BF16 cuBLAS paths
- Multi-GPU peer-copy capability and bandwidth exercise
- CSV/JSON benchmark serialization
- Python benchmark summary and plotting utilities
- CTest host correctness suite
- Nsight Systems and Nsight Compute launch scripts

## Design principles

1. Every CUDA workload has a trusted host-side reference where practical.
2. CUDA API failures are checked rather than ignored.
3. CUDA events time GPU work; CPU wall-clock timing is not substituted for kernel timing.
4. Benchmark output is emitted only from an executed workload.
5. CUDA capability is discovered at configure/runtime instead of assumed.
6. Advanced experiments fail clearly or skip when prerequisites are absent.

## Prerequisites

### Host-only build

- CMake 3.24+
- C++20 compiler
- Python 3.9+ for analysis scripts

### CUDA build

- NVIDIA CUDA Toolkit with `nvcc`
- Compatible NVIDIA driver and CUDA-capable GPU
- cuBLAS and cuRAND from the toolkit
- Nsight Systems / Nsight Compute for profiling workflows

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

If no CUDA compiler is detected, CMake creates a host-only `cuda_xlab` executable backed by explicit CUDA stubs. This allows host utilities/tests to remain usable while preventing false claims that CUDA code ran.

To force host-only configuration:

```bash
cmake -S . -B build -DCUDAX_ENABLE_CUDA=OFF
```

To target specific CUDA architectures:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;86;89"
```

Use architecture values appropriate for the actual deployment GPU.

## CLI

```text
cuda_xlab device-info
cuda_xlab vector-add --size 16777216 --block-size 256 --iterations 20
cuda_xlab vector-add --size 16777216 --block-size 256 --iterations 20 --streams 4
cuda_xlab matrix-add --rows 4096 --cols 4096 --block-x 16 --block-y 16
cuda_xlab matmul --m 2048 --n 2048 --k 2048 --tile 16 --impl tiled
cuda_xlab matmul --m 2048 --n 2048 --k 2048 --impl cublas
cuda_xlab reduction --size 16777216 --block-size 256 --impl shuffle
cuda_xlab scan --size 1048576
cuda_xlab scan --size 1048576 --inclusive
cuda_xlab histogram --size 16777216 --impl shared
cuda_xlab convolution --width 2048 --height 2048 --radius 1 --impl constant
cuda_xlab image --input image.pgm --output-image edge.pgm --threshold 80
cuda_xlab monte-carlo --samples 10000000 --iterations 5
cuda_xlab nbody --particles 4096 --steps 1 --block-size 256
cuda_xlab neural --batch 256 --input-dim 128 --hidden-dim 256 --output-dim 16
cuda_xlab fft --size 1048576 --batches 1 --iterations 10
cuda_xlab memory --bytes 268435456 --iterations 20
cuda_xlab advanced --name streams --size 16777216
cuda_xlab advanced --name unified-memory --size 16777216
cuda_xlab advanced --name warp --size 16777216
cuda_xlab advanced --name atomics --size 16777216
cuda_xlab advanced --name graphs --size 16777216
cuda_xlab advanced --name coalescing --size 16777216
cuda_xlab advanced --name bank-conflicts
cuda_xlab advanced --name divergence --size 16777216
cuda_xlab advanced --name cooperative --size 16777216
cuda_xlab advanced --name thrust --size 16777216
cuda_xlab advanced --name tensor-cores
cuda_xlab advanced --name multi-gpu --size 268435456
```

Benchmark-producing commands accept:

```text
--output benchmarks/results/result.csv
--output benchmarks/results/result.json
```

## Repository layout

```text
CUDA-XLab/
├── include/cudax/          reusable public interfaces
├── src/common/             serialization and CUDA-unavailable backend
├── src/cpu/                trusted CPU reference algorithms
├── src/cuda/               CUDA kernels and CUDA runtime integrations
├── examples/               concept/workload guides
├── advanced/               focused advanced CUDA experiment guides
├── benchmarks/             results, scripts, generated plots
├── profiling/              Nsight workflows
├── python/                 benchmark analysis tools
├── tests/                  host correctness tests
├── docs/                   architecture/performance documentation
└── scripts/                build/test/benchmark/profile automation
```

## Benchmark methodology

For each workload:

1. Create deterministic or seeded input.
2. Execute the CPU reference.
3. Allocate/copy GPU data.
4. Perform a CUDA warm-up launch where launch/JIT effects matter.
5. Time repeated kernel execution with CUDA events.
6. Copy results back.
7. Validate results.
8. Compute metrics only from measured timings.
9. Persist results to CSV/JSON when requested.

Transfer-inclusive speedup and kernel-only performance answer different questions. CUDA-XLab reports components separately so they are not conflated.

## Matrix multiplication

The matrix multiplication path provides:

- `naive`: direct global-memory CUDA kernel
- `tiled`: shared-memory tiling with 8, 16, or 32 tiles
- `cublas`: SGEMM high-performance library reference

The CPU implementation is intended as a correctness reference and baseline, not as a replacement for a tuned CPU BLAS implementation.

## Profiling

`make profile` builds and profiles `vector-add` with Nsight Systems by default.
To select the other backend and workload, use
`make profile PROFILE_MODE=compute PROFILE_WORKLOAD=reduction`.
Use the scripts below to pass additional workload arguments.

### Nsight Systems

```bash
./scripts/profile.sh systems vector-add --size 16777216
```

### Nsight Compute

```bash
./scripts/profile.sh compute matmul --m 2048 --n 2048 --k 2048 --impl tiled
```

See `docs/profiling_guide.md` before interpreting occupancy, memory throughput, scheduler, cache, or warp metrics.

## Benchmark plots

```bash
python3 python/benchmark_parser.py benchmarks/results/*.csv
python3 python/plot_results.py benchmarks/results/result.csv --metric kernel_ms
python3 python/plot_results.py benchmarks/results/result.csv --metric speedup
```

Plots are written to `benchmarks/plots/`.

## Current verification boundary

The repository was created in an environment where `nvcc` and `nvidia-smi` were not available. Therefore:

- CMake host-only configuration: **verified**
- host library compilation: **verified**
- host tests: **verified**
- CUDA compilation: **not verified in this environment**
- GPU runtime tests: **not executed in this environment**
- Nsight profiles: **not executed in this environment**
- performance numbers: **not invented**

Run `scripts/build.sh` and `scripts/test.sh` on the target NVIDIA system to establish CUDA-side evidence.
