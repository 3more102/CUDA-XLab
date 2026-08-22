# Profiling Guide

## Nsight Systems

Use Nsight Systems for the application-level timeline: CPU work, CUDA API calls, kernel launches, copies, synchronization, and stream concurrency.

Questions to ask:

- Are kernels separated by unnecessary device synchronizations?
- Are H2D/D2H transfers dominating total latency?
- Is asynchronous work actually overlapping?
- Are there long CPU launch gaps?

## Nsight Compute

Use Nsight Compute for kernel-level analysis. Useful metric groups include launch configuration, achieved occupancy, scheduler activity, memory throughput, cache behavior, branch/warp efficiency, and shared-memory activity.

Do not optimize from one metric in isolation. For example, low occupancy may be acceptable if compute or memory units are already near the workload's practical limit.

Example:

```bash
ncu --set full -o profiling/nsight_compute/matmul ./build/cuda_xlab matmul --m 2048 --n 2048 --k 2048 --impl tiled
```
