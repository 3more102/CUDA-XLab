# Parallel Reduction

CUDA-XLab exposes the optimization progression as selectable kernels:

- `interleaved`: modulo/interleaved addressing baseline
- `sequential`: sequential shared-memory addressing
- `shared`: shared-memory baseline alias for comparison scripts
- `first-add`: two input elements accumulated during load
- `warp`: block reduction with warp-shuffle finalization
- `shuffle`: grid-stride accumulation plus warp-level shuffle reduction

Example:

```bash
cuda_xlab reduction --size 16777216 --block-size 256 --impl shuffle
```

Sweep every implementation on the same GPU and input size before drawing optimization conclusions.
