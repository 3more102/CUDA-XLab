#!/usr/bin/env python3
import argparse
import csv
import statistics
from pathlib import Path

NUMERIC = {"h2d_ms", "kernel_ms", "d2h_ms", "gpu_total_ms", "cpu_ms", "speedup", "throughput", "gflops", "effective_bandwidth_gbps"}


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(description="Summarize CUDA-XLab benchmark CSV files")
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    rows = []
    for path in args.files:
        rows.extend(read_csv(path))
    if not rows:
        raise SystemExit("No benchmark rows found")
    groups = {}
    for row in rows:
        key = (row.get("algorithm", ""), row.get("implementation", ""), row.get("problem_size", ""))
        groups.setdefault(key, []).append(row)
    for key, items in sorted(groups.items()):
        print(f"\n{key[0]} / {key[1]} / size={key[2]} / samples={len(items)}")
        for metric in ("kernel_ms", "gpu_total_ms", "speedup", "gflops", "effective_bandwidth_gbps"):
            values = [float(r[metric]) for r in items if r.get(metric, "") not in ("", None)]
            if not values:
                continue
            print(f"  {metric:26s} min={min(values):.6g} mean={statistics.fmean(values):.6g} median={statistics.median(values):.6g} max={max(values):.6g}" +
                  (f" stdev={statistics.stdev(values):.6g}" if len(values) > 1 else ""))


if __name__ == "__main__":
    main()
