# CUDA Execution Model

A CUDA kernel launches a **grid** of **thread blocks**. Threads in one block can synchronize with `__syncthreads()` and cooperate through shared memory. Hardware executes threads in groups called **warps** (32 threads on NVIDIA CUDA GPUs).

A block is scheduled onto a Streaming Multiprocessor (SM). Several blocks may reside on one SM concurrently when registers, shared memory, block limits, and thread limits permit it. This resource-dependent concurrency is a major component of occupancy.

CUDA follows a SIMT model: threads have independent state while the warp executes instructions in a coordinated manner. Branches whose conditions differ among lanes can require the warp to execute multiple control-flow paths, reducing useful parallel efficiency.

CUDA-XLab exposes block sizes and tile dimensions because performance should be measured rather than inferred from a single default launch configuration.
