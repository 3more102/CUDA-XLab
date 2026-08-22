#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Plot CUDA-XLab benchmark metric")
    ap.add_argument("csv_file", type=Path)
    ap.add_argument("--metric", default="kernel_ms")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required: python -m pip install matplotlib") from exc
    with args.csv_file.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("CSV contains no rows")
    xs = [int(r["problem_size"]) for r in rows]
    ys = [float(r[args.metric]) for r in rows]
    labels = [r["implementation"] for r in rows]
    fig, ax = plt.subplots()
    for x, y, label in zip(xs, ys, labels):
        ax.scatter([x], [y], label=label)
    ax.set_xlabel("Problem size")
    ax.set_ylabel(args.metric)
    ax.set_title(f"CUDA-XLab: {args.metric}")
    handles, names = ax.get_legend_handles_labels()
    unique = dict(zip(names, handles))
    ax.legend(unique.values(), unique.keys())
    fig.tight_layout()
    out = args.output or Path("benchmarks/plots") / f"{args.csv_file.stem}_{args.metric}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
