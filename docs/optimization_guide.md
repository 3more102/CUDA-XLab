# CUDA Optimization Guide

Use a measurement-driven loop:

1. Establish a correct baseline.
2. Record kernel and transfer timing separately.
3. Profile the baseline.
4. Identify the dominant limiter: memory bandwidth, compute throughput, latency, serialization, launch overhead, or host/device transfer.
5. Change one important variable at a time.
6. Re-run correctness checks.
7. Re-benchmark with multiple iterations.
8. Keep regressions visible instead of deleting inconvenient data.

## Common techniques

- Coalesce global-memory accesses.
- Increase useful data reuse in shared memory/registers.
- Reduce synchronization when correctness allows.
- Replace block-wide reduction phases with warp shuffles when appropriate.
- Privatize contended atomics before a final merge.
- Overlap independent transfers and kernels with streams plus pinned memory.
- Use CUDA Graphs for stable repeated launch sequences where launch overhead is material.
- Compare custom kernels against mature libraries such as cuBLAS/CUB.

High occupancy is not itself the objective. A kernel can run faster at lower occupancy if it gains instruction-level parallelism, data reuse, or avoids costly spills.
