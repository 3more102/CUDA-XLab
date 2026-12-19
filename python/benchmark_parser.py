#!/usr/bin/env python3
import argparse
import csv
import math
import statistics
from pathlib import Path

SUMMARY_METRICS = ("kernel_ms", "gpu_total_ms", "speedup", "gflops", "effective_bandwidth_gbps")


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            for metric in SUMMARY_METRICS:
                value = row.get(metric)
                if value in ("", None):
                    continue
                try:
                    valid = math.isfinite(float(value))
                except ValueError:
                    valid = False
                if not valid:
                    raise ValueError(f"{path}: CSV line {reader.line_num}: {metric} must be a finite number")
            rows.append(row)
        return rows


def main():
    ap = argparse.ArgumentParser(description="Summarize CUDA-XLab benchmark CSV files")
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    rows = []
    try:
        for path in args.files:
            rows.extend(read_csv(path))
    except (OSError, ValueError, csv.Error) as exc:
        ap.error(str(exc))
    if not rows:
        raise SystemExit("No benchmark rows found")
    groups = {}
    for row in rows:
        key = (row.get("algorithm", ""), row.get("implementation", ""), row.get("problem_size", ""))
        groups.setdefault(key, []).append(row)
    for key, items in sorted(groups.items()):
        print(f"\n{key[0]} / {key[1]} / size={key[2]} / samples={len(items)}")
        for metric in SUMMARY_METRICS:
            values = [float(r[metric]) for r in items if r.get(metric, "") not in ("", None)]
            if not values:
                continue
            print(f"  {metric:26s} min={min(values):.6g} mean={statistics.fmean(values):.6g} median={statistics.median(values):.6g} max={max(values):.6g}" +
                  (f" stdev={statistics.stdev(values):.6g}" if len(values) > 1 else ""))


if __name__ == "__main__":
    main()
