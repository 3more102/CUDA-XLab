# Contributing

1. Keep CPU references deterministic when practical.
2. Add validation for every numerical CUDA implementation.
3. Use CUDA events for GPU timing.
4. Do not commit invented benchmark numbers.
5. Record GPU/toolkit identity with measured results.
6. Keep optimization variants measurable and independently selectable.
7. Run host tests and CUDA smoke tests before claiming a change passes.
8. Prefer small, reviewable commits with `feat:`, `perf:`, `test:`, `fix:`, or `docs:` prefixes.
