#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path


def positive_finite(value):
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive finite value") from None
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite value")
    return number


def measured_rates(rows):
    for number, row in enumerate(rows, start=2):
        raw = (row.get("gflops") or "").strip()
        if not raw:
            yield None
            continue
        try:
            value = float(raw)
        except ValueError:
            value = math.nan
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"row {number}: gflops must be a nonnegative finite value")
        yield value


def main():
    ap = argparse.ArgumentParser(description="Roofline-style classification for a measured CUDA-XLab row")
    ap.add_argument("csv_file", type=Path)
    ap.add_argument("--peak-gflops", type=positive_finite, required=True, help="Measured or vendor-specified peak compute rate for the precision under study")
    ap.add_argument("--peak-bandwidth-gbps", type=positive_finite, required=True, help="Theoretical or independently measured device-memory bandwidth")
    ap.add_argument("--arithmetic-intensity", type=positive_finite, required=True, help="Useful floating-point operations per byte of DRAM traffic for the workload model")
    args = ap.parse_args()
    with args.csv_file.open(newline="", encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    if not rows: raise SystemExit("No benchmark rows")
    ridge=args.peak_gflops/args.peak_bandwidth_gbps
    ceiling=min(args.peak_gflops,args.arithmetic_intensity*args.peak_bandwidth_gbps)
    if not math.isfinite(ridge) or min(ridge, ceiling) <= 0:
        ap.error("roofline model is outside supported numeric range")
    try:
        rates = list(measured_rates(rows))
    except ValueError as error:
        ap.error(str(error))
    regime="memory-bound roofline region" if args.arithmetic_intensity<ridge else "compute-bound roofline region"
    print(f"ridge point: {ridge:.6g} FLOP/byte")
    print(f"workload arithmetic intensity: {args.arithmetic_intensity:.6g} FLOP/byte -> {regime}")
    print(f"roofline ceiling at this intensity: {ceiling:.6g} GFLOP/s")
    for r, measured in zip(rows, rates):
        label = f"{r['algorithm']}/{r['implementation']}/size={r['problem_size']}"
        if measured is None:
            print(f"{label}: measured=n/a, roofline efficiency=n/a")
        else:
            eff = measured / ceiling * 100.0
            print(f"{label}: measured={measured:.6g} GFLOP/s, roofline efficiency={eff:.2f}%")

if __name__ == "__main__": main()
