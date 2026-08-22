# CUDA-XLab Engineering Report

## Verification state

The project was assembled in an environment without an NVIDIA CUDA compiler/runtime (`nvcc` and `nvidia-smi` were not available). Consequently, no CUDA kernel timing, GPU throughput, GPU speedup, occupancy, cache metric, or power/performance claim is recorded here.

## Verified in the creation environment

- CMake host-only configuration succeeds.
- C++ host libraries and CLI compile successfully with GCC.
- CTest host correctness suite passes.
- Python benchmark/report scripts pass Python bytecode compilation.
- CUDA-unavailable behavior is explicit and returns a non-success status rather than fabricating output.

## GPU report population

After real benchmark CSVs are produced on an NVIDIA system, generate a measured report with `python/generate_report.py`. That report consumes recorded workload rows and does not synthesize missing performance numbers.
