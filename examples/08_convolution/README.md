# 2D Convolution

Implementations:

- `naive`: input and filter fetched from global memory.
- `constant`: filter coefficients in CUDA constant memory.
- `tiled`: input tile plus halo staged in shared memory and filter in constant memory.
- `optimized`: currently selects the tiled/constant strategy and is kept as a stable benchmark label for further tuning.

```bash
cuda_xlab convolution --width 2048 --height 2048 --radius 1 --impl tiled
```
