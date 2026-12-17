import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "python" / "compare_results.py"


class CompareResultsCLI(unittest.TestCase):
    def compare(self, baseline, candidate):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("old.csv", "new.csv")]
            for path, rows in zip(paths, (baseline, candidate)):
                with path.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["algorithm", "implementation", "problem_size",
                                     "block_size", "grid_size", "kernel_ms"])
                    writer.writerows(("reduction", "gpu", 4096, *row) for row in rows)
            return subprocess.run([sys.executable, str(SCRIPT), *paths],
                                  text=True, capture_output=True)

    def test_compares_launch_configurations_independently(self):
        result = self.compare([(64, 64, 2), (128, 32, 8)],
                              [(128, 32, 4), (64, 64, 3)])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("'64', '64'): 2 -> 3 (+50.00%)", result.stdout)
        self.assertIn("'128', '32'): 8 -> 4 (-50.00%)", result.stdout)

    def test_never_compares_different_grid_sizes(self):
        result = self.compare([(64, 64, 2)], [(64, 32, 4)])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No matching benchmark configurations", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_reduces_repeated_samples_using_median(self):
        result = self.compare([(64, 64, 1), (64, 64, 3), (64, 64, 50)],
                              [(64, 64, 10), (64, 64, 2), (64, 64, 1)])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("3 -> 2 (-33.33%)", result.stdout)


if __name__ == "__main__":
    unittest.main()
