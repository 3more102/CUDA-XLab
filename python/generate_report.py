#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Generate a measured CUDA-XLab Markdown report")
    ap.add_argument("csv_files", nargs="+", type=Path)
    ap.add_argument("--output", type=Path, default=Path("benchmarks/ENGINEERING_REPORT.md"))
    args = ap.parse_args()
    rows=[]
    for path in args.csv_files:
        with path.open(newline="", encoding="utf-8") as f: rows += list(csv.DictReader(f))
    if not rows: raise SystemExit("No measured benchmark rows")
    lines=["# CUDA-XLab Engineering Report","","This report is generated only from supplied benchmark CSV rows.","",
           "| Algorithm | Implementation | Size | Block size | Grid size | Kernel ms | GPU total ms | CPU ms | Speedup | GFLOP/s | Bandwidth GB/s | Validation | GPU | CUDA |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for r in rows:
        block = (r.get("block_size") or "").strip() or "Not recorded"
        grid = (r.get("grid_size") or "").strip() or "Not recorded"
        lines.append(f"| {r['algorithm']} | {r['implementation']} | {r['problem_size']} | {block} | {grid} | {r['kernel_ms']} | {r['gpu_total_ms']} | {r['cpu_ms']} | {r['speedup']} | {r['gflops']} | {r['effective_bandwidth_gbps']} | {r['validation']} | {r['gpu_name']} | {r['cuda_version']} |")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(args.output)

if __name__ == "__main__": main()
