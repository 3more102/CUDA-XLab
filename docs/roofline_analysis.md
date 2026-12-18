# Roofline-Style Analysis

CUDA-XLab does not hard-code a GPU's peak compute rate or DRAM bandwidth because those values depend on the exact GPU, precision, clocks, power state, and measurement definition.

Use `python/roofline.py` with:

- a peak compute rate appropriate to the tested precision,
- a peak or independently measured device-memory bandwidth,
- an arithmetic-intensity model for the workload.

The script computes the ridge point, identifies the memory- or compute-bound roofline region, calculates the roofline ceiling at the supplied arithmetic intensity, and compares measured GFLOP/s from the benchmark CSV with that ceiling.

This is intentionally a roofline-style model rather than a claim that every workload exactly reaches a two-parameter roofline. Latency, instruction mix, occupancy, cache behavior, launch overhead, synchronization, and data movement outside DRAM can all reduce achieved performance.

The model requires positive finite peak rates and arithmetic intensity. A blank measured GFLOP/s cell is reported as unavailable, not as a zero measurement. Negative or non-finite measured values are rejected.
