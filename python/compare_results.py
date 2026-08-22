#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


def load(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return {(r["algorithm"], r["implementation"], r["problem_size"]): r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--metric", default="kernel_ms")
    args = ap.parse_args()
    a, b = load(args.baseline), load(args.candidate)
    for key in sorted(a.keys() & b.keys()):
        old, new = float(a[key][args.metric]), float(b[key][args.metric])
        pct = ((new - old) / old * 100.0) if old else float("nan")
        print(f"{key}: {old:.6g} -> {new:.6g} ({pct:+.2f}%)")


if __name__ == "__main__":
    main()
