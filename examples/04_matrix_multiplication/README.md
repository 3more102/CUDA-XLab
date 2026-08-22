# Matrix Multiplication

Naive, shared-memory tiled and cuBLAS SGEMM comparison.

Run:

```bash
cuda_xlab matmul --m 2048 --n 2048 --k 2048 --tile 16 --impl tiled
```

Use `--output benchmarks/results/<name>.csv` on benchmark-producing commands to persist measured results.
