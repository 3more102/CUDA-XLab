#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Roofline-style classification for a measured CUDA-XLab row")
    ap.add_argument("csv_file", type=Path)
    ap.add_argument("--peak-gflops", type=float, required=True, help="Measured or vendor-specified peak compute rate for the precision under study")
    ap.add_argument("--peak-bandwidth-gbps", type=float, required=True, help="Theoretical or independently measured device-memory bandwidth")
    ap.add_argument("--arithmetic-intensity", type=float, required=True, help="Useful floating-point operations per byte of DRAM traffic for the workload model")
    args = ap.parse_args()
    with args.csv_file.open(newline="", encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    if not rows: raise SystemExit("No benchmark rows")
    ridge=args.peak_gflops/args.peak_bandwidth_gbps
    ceiling=min(args.peak_gflops,args.arithmetic_intensity*args.peak_bandwidth_gbps)
    regime="memory-bound roofline region" if args.arithmetic_intensity<ridge else "compute-bound roofline region"
    print(f"ridge point: {ridge:.6g} FLOP/byte")
    print(f"workload arithmetic intensity: {args.arithmetic_intensity:.6g} FLOP/byte -> {regime}")
    print(f"roofline ceiling at this intensity: {ceiling:.6g} GFLOP/s")
    for r in rows:
        measured=float(r.get("gflops") or 0.0)
        eff=(measured/ceiling*100.0) if ceiling and measured else 0.0
        print(f"{r['algorithm']}/{r['implementation']}/size={r['problem_size']}: measured={measured:.6g} GFLOP/s, roofline efficiency={eff:.2f}%")

if __name__ == "__main__": main()
