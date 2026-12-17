#!/usr/bin/env python3
import argparse
import csv
import math
import statistics
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

SUMMARY_METRICS = ("kernel_ms", "gpu_total_ms", "speedup")


def run(cmd):
    p = subprocess.run(cmd, text=True, capture_output=True)
    if p.returncode:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout}\n{p.stderr}")


def read_one(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise RuntimeError(f"expected one benchmark row in {path}")
    return rows[0]


def main():
    ap = argparse.ArgumentParser(description="Repeat a CUDA-XLab workload and summarize measured distributions")
    ap.add_argument("workload", choices=["vector-add", "matrix-add", "matmul", "reduction", "scan", "histogram", "convolution"])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--exe", default="./build/cuda_xlab")
    ap.add_argument("--out", type=Path, default=Path("benchmarks/results/sweep.csv"))
    args, extra = ap.parse_known_args()
    if args.runs < 1:
        ap.error("--runs must be at least 1")
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".sweep-", dir=args.out.parent) as scratch:
            collected = []
            values = {name: [] for name in SUMMARY_METRICS}
            for i in range(args.runs):
                one = Path(scratch) / f"run-{i + 1}.csv"
                run([args.exe, args.workload, *extra, "--output", str(one)])
                if not one.is_file():
                    raise RuntimeError(f"run {i + 1} did not produce a benchmark CSV")
                row = read_one(one)
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"run {i + 1} produced a malformed CSV row")
                if collected and row.keys() != collected[0].keys():
                    raise ValueError(f"run {i + 1} changed the benchmark CSV columns")
                for metric in SUMMARY_METRICS:
                    try:
                        value = float(row[metric])
                    except (KeyError, ValueError) as exc:
                        raise ValueError(f"run {i + 1} has invalid {metric}") from exc
                    if not math.isfinite(value):
                        raise ValueError(f"run {i + 1} has non-finite {metric}")
                    values[metric].append(value)
                collected.append(row)
            staged = Path(scratch) / "combined.csv"
            with staged.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=collected[0].keys())
                writer.writeheader()
                writer.writerows(collected)
            staged.replace(args.out)
    except (OSError, RuntimeError, ValueError, csv.Error) as exc:
        ap.exit(2, f"sweep: {exc}\n")
    print(f"wrote {args.out}")
    for metric, vals in values.items():
        print(f"{metric}: min={min(vals):.6g} max={max(vals):.6g} mean={statistics.fmean(vals):.6g} median={statistics.median(vals):.6g} stdev={statistics.stdev(vals) if len(vals)>1 else 0:.6g}")


if __name__ == "__main__":
    main()
