# Architecture

```mermaid
flowchart LR
  CLI[cuda_xlab CLI] --> API[Backend API]
  API --> CPU[CPU reference algorithms]
  API --> CUDA[CUDA backend]
  CUDA --> K[Custom CUDA kernels]
  CUDA --> LIB[NVIDIA libraries: cuBLAS/CUB]
  K --> TIMER[CUDA event timing]
  CPU --> VALID[Validation]
  CUDA --> VALID
  VALID --> RESULT[BenchmarkResult]
  RESULT --> TERM[Terminal report]
  RESULT --> CSV[CSV]
  RESULT --> JSON[JSON]
  CSV --> PY[Python analysis]
  JSON --> PY
```

The public headers deliberately separate data types, CPU algorithms, CUDA backend entry points, timing, validation, and serialization. A host-only stub backend preserves the CLI contract when CUDA is unavailable without pretending that GPU operations succeeded.
