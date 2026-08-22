# GPU Memory Hierarchy

## Registers
Per-thread, low-latency storage. Excessive register demand can reduce resident warps/blocks and may cause spilling.

## Shared memory
Program-managed on-chip storage shared by threads in one block. It is valuable for tiling and reuse, but capacity and bank access patterns matter.

## Global memory
Large device DRAM. Access efficiency depends strongly on memory coalescing, locality, cache behavior, and arithmetic intensity.

## Constant memory
Read-only device memory with caching behavior useful when many threads read the same small coefficients. CUDA-XLab's constant-filter convolution demonstrates this pattern.

## L1/L2 caches
Hardware-managed caches that influence observed global-memory traffic. Cache hit rates must be interpreted alongside workload access patterns.

## Host memory
Pageable memory normally requires driver staging for DMA transfers. Pinned/page-locked host memory can enable higher transfer throughput and is required for useful asynchronous transfer overlap in common stream pipelines.

## Unified Memory
Managed allocations provide a unified virtual address space with runtime migration. Prefetch and memory-advice APIs can reduce avoidable page-fault migration in appropriate access patterns.
