#!/usr/bin/env python3
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median


KEY_FIELDS = ("algorithm", "implementation", "problem_size", "block_size", "grid_size")


def load(path, metric):
    samples = defaultdict(list)
    with Path(path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            # Older exports may omit launch dimensions. They match only
            # other exports with the same missing dimensions.
            key = tuple(row[field] for field in KEY_FIELDS[:3]) + tuple(
                row.get(field) or "" for field in KEY_FIELDS[3:]
            )
            samples[key].append(float(row[metric]))
    return {key: median(values) for key, values in samples.items()}


def main():
    ap = argparse.ArgumentParser(
        description="Compare median metrics for matching benchmark launch configurations"
    )
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--metric", default="kernel_ms")
    args = ap.parse_args()
    a, b = load(args.baseline, args.metric), load(args.candidate, args.metric)
    common = a.keys() & b.keys()
    if not common:
        ap.error("No matching benchmark configurations")
    for key in sorted(common):
        old, new = a[key], b[key]
        pct = ((new - old) / old * 100.0) if old else float("nan")
        print(f"{key}: {old:.6g} -> {new:.6g} ({pct:+.2f}%)")


if __name__ == "__main__":
    main()
