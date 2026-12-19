from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "python" / "benchmark_parser.py"
HEADER = "algorithm,implementation,problem_size,kernel_ms,gpu_total_ms,gflops"


class BenchmarkValidationCLI(unittest.TestCase):
    def run_csvs(self, *contents):
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for i, data in enumerate(contents):
                f = Path(temp) / f"sample-{i}.csv"
                f.write_text(HEADER + "\n" + data + "\n", encoding="utf-8")
                paths.append(f)
            return subprocess.run([sys.executable, str(SCRIPT), *paths],
                                  text=True, capture_output=True)

    def test_single_nonfinite_sample_exits_without_report(self):
        for value in ("NaN", "+inf", "-inf", "1e999"):
            with self.subTest(value=value):
                result = self.run_csvs(f"reduce,gpu,4096,{value},,")
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("CSV line 2: kernel_ms must be a finite number", result.stderr)

    def test_invalid_later_file_never_prints_partial_summary(self):
        result = self.run_csvs("aaa,gpu,4096,2,,", "zzz,gpu,4096,2,,invalid")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("sample-1.csv: CSV line 2: gflops must be a finite number", result.stderr)

    def test_blank_optional_metrics_and_finite_statistics_still_work(self):
        result = self.run_csvs("reduce,gpu,4096,1,,2\nreduce,gpu,4096,3,8,")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("min=1 mean=2 median=2 max=3", result.stdout)
        self.assertIn("min=8 mean=8 median=8 max=8", result.stdout)
        self.assertIn("min=2 mean=2 median=2 max=2", result.stdout)
