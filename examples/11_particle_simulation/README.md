# N-Body Simulation

Two all-pairs GPU kernels are available:

- `global`: each interaction reads body data directly from global memory.
- `tiled`: body positions are staged in shared-memory tiles and reused by the block.

```bash
cuda_xlab nbody --particles 4096 --steps 1 --block-size 256 --impl global
cuda_xlab nbody --particles 4096 --steps 1 --block-size 256 --impl tiled
```

Both are compared with the CPU all-pairs reference using identical initial conditions.
