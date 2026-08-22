# CUDA Streams

Four pinned-memory streams overlap H2D, SAXPY kernel work and D2H copies.

Run:

```bash
cuda_xlab advanced --name streams --size 16777216 --iterations 20
```
