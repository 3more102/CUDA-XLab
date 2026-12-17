"""Regression tests for the sweep CLI; no CUDA device needed."""
import contextlib
import csv
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/scripts/sweep.py"
SPEC = importlib.util.spec_from_file_location("sweep", SCRIPT)
SWEEP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SWEEP)

HEADER = "kernel_ms,gpu_total_ms,speedup\n"


class SweepTests(unittest.TestCase):
    def invoke(self, output, worker, runs=2):
        out, err = io.StringIO(), io.StringIO()
        argv = [str(SCRIPT), "vector-add", "--out", str(output), "--runs", str(runs)]
        with patch.object(sys, "argv", argv), patch.object(SWEEP, "run", worker):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    SWEEP.main()
                except SystemExit as exc:
                    return exc.code, out.getvalue(), err.getvalue()
        return 0, out.getvalue(), err.getvalue()

    def test_prior_run_is_not_reused_when_worker_omits_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sweep.csv"
            output.write_text("previous complete report\n")
            old_run = output.with_name("sweep_run0.csv")
            stale = HEADER + "99,100,101\n"
            old_run.write_text(stale)
            code, _, stderr = self.invoke(output, lambda _: None, runs=1)
            self.assertEqual(code, 2)
            self.assertIn("run 1 did not produce a benchmark CSV", stderr)
            self.assertEqual(output.read_text(), "previous complete report\n")
            self.assertEqual(old_run.read_text(), stale)

    def test_success_replaces_report_with_fresh_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "deep" / "sweep.csv"
            seen = []
            def worker(args):
                path = Path(args[-1])
                self.assertFalse(path.exists())
                seen.append(path)
                path.write_text(HEADER + f"{len(seen)},3,2\n")
            code, stdout, stderr = self.invoke(output, worker)
            self.assertEqual((code, stderr), (0, ""))
            self.assertIn("kernel_ms: min=1 max=2", stdout)
            with output.open() as f:
                self.assertEqual([r["kernel_ms"] for r in csv.DictReader(f)], ["1", "2"])
            self.assertEqual(len(set(seen)), 2)

    def test_bad_second_trial_preserves_existing_report(self):
        for bad_row in ("1,2,nan", "1,2", "1,2,3,4"):
            with self.subTest(bad_row=bad_row), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "sweep.csv"
                output.write_text("previous complete report\n")
                rows = iter(("1,2,3", bad_row))
                def worker(args):
                    Path(args[-1]).write_text(HEADER + next(rows) + "\n")
                code, _, stderr = self.invoke(output, worker)
                self.assertEqual(code, 2)
                self.assertIn("run 2", stderr)
                self.assertEqual(output.read_text(), "previous complete report\n")

    def test_zero_runs_is_a_cli_usage_error(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sweep.csv"
            code, _, stderr = self.invoke(output, lambda _: self.fail("worker called"), runs=0)
            self.assertEqual(code, 2)
            self.assertIn("--runs must be at least 1", stderr)
            self.assertFalse(output.exists())
