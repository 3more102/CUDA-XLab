# Benchmark Methodology

- Build Release configuration for performance measurements.
- Fix workload sizes and random seeds.
- Warm up GPU kernels before recording steady-state kernel timing.
- Use CUDA events for GPU elapsed time.
- Report transfer time, kernel time, and transfer-inclusive GPU time separately.
- Repeat kernel measurements and summarize distributions for sweep runs.
- Validate each measured implementation against its reference result.
- Record GPU identity and CUDA runtime version with each benchmark.
- Avoid comparing results from different power modes, thermal states, driver/toolkit versions, or GPUs as if they were identical environments.

For matrix multiplication, GFLOP/s is computed from approximately `2*M*N*K` floating-point operations. For bandwidth-oriented kernels, effective bandwidth is calculated from known logical bytes moved divided by measured kernel time; it is not automatically identical to physical DRAM traffic.
