import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "python" / "compare_results.py"


class CompareCoverageCLI(unittest.TestCase):
    def compare(self, baseline, candidate, *options):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("old.csv", "new.csv")]
            for path, rows in zip(paths, (baseline, candidate)):
                with path.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["algorithm", "implementation", "problem_size", "kernel_ms"])
                    writer.writerows(("reduce", key, 4096, val) for key, val in rows)
            return subprocess.run([sys.executable, str(SCRIPT), *paths, *options],
                                  text=True, capture_output=True)

    def test_partial_reports_missing_and_added_variants(self):
        result = self.compare([("shared", 2), ("missing", 8)],
                              [("shared", 3), ("added", 4)])
        self.assertEqual(result.returncode, 0)
        self.assertIn("1 matched, 1 baseline-only, 1 candidate-only", result.stderr)
        self.assertIn("Baseline only: ('reduce', 'missing', '4096')", result.stderr)
        self.assertIn("Candidate only: ('reduce', 'added', '4096')", result.stderr)
        self.assertEqual(len(result.stdout.splitlines()), 1)

    def test_strict_rejects_partial_without_printing_results(self):
        result = self.compare([("shared", 2), ("missing", 8)],
                              [("shared", 3)], "--require-complete")
        self.assertEqual(result.returncode, 2)
        self.assertIn("1 matched, 1 baseline-only, 0 candidate-only", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_strict_accepts_identical_coverage(self):
        result = self.compare([("shared", 2)], [("shared", 3)], "--require-complete")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("2 -> 3 (+50.00%)", result.stdout)
        self.assertEqual(result.stderr, "")
