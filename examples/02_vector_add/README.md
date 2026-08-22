# Vector Addition

CPU reference, CUDA kernel, transfer/kernel timing, validation and effective bandwidth.

Run:

```bash
cuda_xlab vector-add --size 16777216 --block-size 256 --iterations 20
```

Use `--output benchmarks/results/<name>.csv` on benchmark-producing commands to persist measured results.
