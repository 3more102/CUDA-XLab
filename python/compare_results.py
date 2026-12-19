#!/usr/bin/env python3
import argparse
import csv
import sys
from pathlib import Path


def load(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return {(r["algorithm"], r["implementation"], r["problem_size"]): r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--metric", default="kernel_ms")
    ap.add_argument("--require-complete", action="store_true",
                    help="Reject comparisons with baseline-only or candidate-only configurations")
    args = ap.parse_args()
    a, b = load(args.baseline), load(args.candidate)
    common = a.keys() & b.keys()
    baseline_only, candidate_only = a.keys() - b.keys(), b.keys() - a.keys()
    if baseline_only or candidate_only:
        detail = (f"Partial benchmark comparison: {len(common)} matched, "
                  f"{len(baseline_only)} baseline-only, {len(candidate_only)} candidate-only")
        for label, unmatched in (("Baseline only", baseline_only), ("Candidate only", candidate_only)):
            for key in sorted(unmatched):
                print(f"{label}: {key}", file=sys.stderr)
        if args.require_complete:
            ap.error(detail)
        print(f"Warning: {detail}", file=sys.stderr)
    for key in sorted(common):
        old, new = float(a[key][args.metric]), float(b[key][args.metric])
        pct = ((new - old) / old * 100.0) if old else float("nan")
        print(f"{key}: {old:.6g} -> {new:.6g} ({pct:+.2f}%)")


if __name__ == "__main__":
    main()
