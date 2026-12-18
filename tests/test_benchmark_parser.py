"""Exercise the CLI with synthetic CSV rows, not measured benchmark results."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "python" / "benchmark_parser.py"


class BenchmarkParserTests(unittest.TestCase):
    def summarize(self, *rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trials.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            return subprocess.check_output([sys.executable, str(SCRIPT), str(path)], text=True)

    def test_splits_recorded_device_launch_and_validation(self):
        base = dict(algorithm="matrix-add", implementation="base", problem_size=64,
                    block_size=8, grid_size=8, gpu_name="Fixture A",
                    cuda_version="12.0", validation="PASS", kernel_ms=1)
        report = self.summarize(base, dict(base, kernel_ms=3),
                                dict(base, gpu_name="Fixture B", kernel_ms=10),
                                dict(base, cuda_version="13.0", kernel_ms=20),
                                dict(base, block_size=16, kernel_ms=30),
                                dict(base, grid_size=16, kernel_ms=40),
                                dict(base, validation="FAIL", kernel_ms=50))
        self.assertEqual(report.count("samples=1"), 5)
        self.assertEqual(report.count("samples=2"), 1)
        self.assertIn("min=1 mean=2 median=2 max=3", report)
        self.assertIn("block_size=16", report)
        self.assertIn("validation=FAIL", report)
        self.assertIn("gpu_name=Fixture B", report)

    def test_partial_legacy_rows_keep_aggregating(self):
        base = dict(algorithm="legacy", implementation="base", problem_size=8, kernel_ms=2)
        report = self.summarize(base, dict(base, kernel_ms=4))
        self.assertIn("legacy / base / size=8 / samples=2", report)
        self.assertIn("min=2 mean=3 median=3 max=4", report)


if __name__ == "__main__":
    unittest.main()
