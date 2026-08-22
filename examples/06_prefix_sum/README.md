# Prefix Scan

Two GPU paths are available:

- `naive`: iterative Hillis-Steele-style global scan, intentionally useful as an optimization baseline.
- `cub`: CUB DeviceScan high-performance library reference.

```bash
cuda_xlab scan --size 1048576 --inclusive --impl naive
cuda_xlab scan --size 1048576 --inclusive --impl cub
```

Both paths are checked against the same CPU inclusive/exclusive reference.
