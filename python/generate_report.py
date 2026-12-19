#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


REPORT_FIELDS = (
    "algorithm", "implementation", "problem_size", "kernel_ms",
    "gpu_total_ms", "cpu_ms", "speedup", "gflops",
    "effective_bandwidth_gbps", "validation", "gpu_name", "cuda_version",
)


def markdown_cell(value):
    """Preserve one physical row per record and one cell per field."""
    # Encode the Markdown table delimiter and the escape character themselves.
    # Escape ampersands first so literal entity-like labels still round-trip.
    value = str(value).replace("&", "&amp;").replace("\\", "&#92;").replace("|", "&#124;")
    return value.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ↵ ")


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
           "| Algorithm | Implementation | Size | Kernel ms | GPU total ms | CPU ms | Speedup | GFLOP/s | Bandwidth GB/s | Validation | GPU | CUDA |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join(markdown_cell(r[field]) for field in REPORT_FIELDS) + " |")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(args.output)

if __name__ == "__main__": main()
