#!/usr/bin/env bash
set -euo pipefail
mode="${1:-}"
shift || true
workload="${1:-vector-add}"
shift || true
mkdir -p profiling/nsight_systems profiling/nsight_compute
case "$mode" in
  systems)
    command -v nsys >/dev/null || { echo "nsys not found" >&2; exit 2; }
    nsys profile -o "profiling/nsight_systems/${workload}" ./build/cuda_xlab "$workload" "$@"
    ;;
  compute)
    command -v ncu >/dev/null || { echo "ncu not found" >&2; exit 2; }
    ncu --set full -o "profiling/nsight_compute/${workload}" ./build/cuda_xlab "$workload" "$@"
    ;;
  *) echo "Usage: scripts/profile.sh systems|compute WORKLOAD [args...]" >&2; exit 2 ;;
esac
