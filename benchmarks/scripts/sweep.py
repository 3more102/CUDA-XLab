#!/usr/bin/env python3
import argparse
import csv
import statistics
import subprocess
from pathlib import Path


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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    collected = []
    for i in range(args.runs):
        one = args.out.with_name(f"{args.out.stem}_run{i}{args.out.suffix}")
        run([args.exe, args.workload, *extra, "--output", str(one)])
        collected.append(read_one(one))
    fields = collected[0].keys()
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(collected)
    print(f"wrote {args.out}")
    for metric in ("kernel_ms", "gpu_total_ms", "speedup"):
        vals = [float(r[metric]) for r in collected]
        print(f"{metric}: min={min(vals):.6g} max={max(vals):.6g} mean={statistics.fmean(vals):.6g} median={statistics.median(vals):.6g} stdev={statistics.stdev(vals) if len(vals)>1 else 0:.6g}")


if __name__ == "__main__":
    main()
