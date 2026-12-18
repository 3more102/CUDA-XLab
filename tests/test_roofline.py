"""Exercise the roofline CLI with synthetic rows (not GPU measurements)."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "python" / "roofline.py"


class RooflineTests(unittest.TestCase):
    def run_cli(self, rates, *, peak="100", bandwidth="10", intensity="2"):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("algorithm", "implementation", "problem_size", "gflops"))
                for index, rate in enumerate(rates):
                    writer.writerow(("example", f"impl-{index}", 64, rate))
            return subprocess.run([sys.executable, str(SCRIPT), str(path),
                                   "--peak-gflops", peak, "--peak-bandwidth-gbps", bandwidth,
                                   "--arithmetic-intensity", intensity],
                                  capture_output=True, text=True)

    def test_rejects_nonphysical_model_parameters_before_emitting_results(self):
        for kwargs, name in (({"peak": "nan"}, "--peak-gflops"),
                             ({"bandwidth": "0"}, "--peak-bandwidth-gbps"),
                             ({"intensity": "-2"}, "--arithmetic-intensity")):
            with self.subTest(kwargs=kwargs):
                result = self.run_cli(["1"], **kwargs)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn(f"argument {name}: expected a positive finite value", result.stderr)

    def test_rejects_bad_rate_before_partial_summary(self):
        for rate in ("nan", "inf", "-1", "unknown"):
            with self.subTest(rate=rate):
                result = self.run_cli(["1", rate])
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("row 3: gflops must be a nonnegative finite value", result.stderr)

    def test_missing_rate_is_not_a_zero_measurement(self):
        result = self.run_cli(["", "0", "30"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("impl-0/size=64: measured=n/a, roofline efficiency=n/a", result.stdout)
        self.assertIn("impl-1/size=64: measured=0 GFLOP/s, roofline efficiency=0.00%", result.stdout)
        self.assertIn("impl-2/size=64: measured=30 GFLOP/s, roofline efficiency=150.00%", result.stdout)


if __name__ == "__main__":
    unittest.main()
