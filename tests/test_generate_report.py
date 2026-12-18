import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "python" / "generate_report.py"


class GenerateReport(unittest.TestCase):
    def test_report_keeps_launch_geometry_distinct_and_legacy_unknown(self):
        common = dict(algorithm="demo", implementation="same", problem_size="1024",
                      kernel_ms="0.1", gpu_total_ms="0.2", cpu_ms="0.3",
                      speedup="3", gflops="1", effective_bandwidth_gbps="2",
                      validation="passed", gpu_name="synthetic", cuda_version="fixture")
        with tempfile.TemporaryDirectory() as tmp:
            new, old, output = (Path(tmp) / name for name in ("new.csv", "old.csv", "out.md"))
            with new.open("w", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=[*common, "block_size", "grid_size"])
                writer.writeheader()
                for block, grid in ((64, 16), (128, 8)):
                    writer.writerow(dict(common, block_size=block, grid_size=grid))
            with old.open("w", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=list(common))
                writer.writeheader()
                writer.writerow(common)
            subprocess.run([sys.executable, str(SCRIPT), str(new), str(old), "--output", str(output)],
                           check=True, capture_output=True)
            markdown = output.read_text()
        self.assertIn("| Size | Block size | Grid size | Kernel ms |", markdown)
        self.assertIn("| demo | same | 1024 | 64 | 16 | 0.1 |", markdown)
        self.assertIn("| demo | same | 1024 | 128 | 8 | 0.1 |", markdown)
        self.assertIn("| demo | same | 1024 | Not recorded | Not recorded | 0.1 |", markdown)
