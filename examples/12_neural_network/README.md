# Neural Inference Kernels

Custom dense, bias, ReLU and softmax kernels checked against CPU inference.

Run:

```bash
cuda_xlab neural --batch 256 --input-dim 128 --hidden-dim 256 --output-dim 16
```

Use `--output benchmarks/results/<name>.csv` on benchmark-producing commands to persist measured results.
