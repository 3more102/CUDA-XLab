import csv
from html import unescape
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "python" / "generate_report.py"
FIELDS = ("algorithm", "implementation", "problem_size", "kernel_ms",
          "gpu_total_ms", "cpu_ms", "speedup", "gflops",
          "effective_bandwidth_gbps", "validation", "gpu_name", "cuda_version")


def fixture_csv(first, second):
    rows = StringIO(newline="")
    writer = csv.writer(rows)
    writer.writerow(FIELDS)
    for impl, gpu in (first, second):
        writer.writerow(("matmul", impl, "256", "0.5", "0.7", "1.4",
                         "2", "8", "0.2", "PASS", gpu, "12.4"))
    return rows.getvalue()


class ReportTableTest(unittest.TestCase):
    def report(self, a, b):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            csv_path, md_path = path / "timings.csv", path / "report.md"
            csv_path.write_text(fixture_csv(a, b), encoding="utf-8", newline="")
            proc = subprocess.run([sys.executable, str(SCRIPT), str(csv_path),
                                   "--output", str(md_path)], text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return md_path.read_text(encoding="utf-8")

    def values(self, text):
        rows = [line.strip("|").split("|") for line in text.splitlines()
                if line.startswith("| matmul |")]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(len(cells) == 12 for cells in rows), rows)
        return [[unescape(c.strip()) for c in row] for row in rows]

    def test_pipe_ampersand_and_existing_backslash_do_not_shift_columns(self):
        values = self.values(self.report(
            (r"tiled\|vector", "Lab GPU | B & C"),
            ("literal &#124; | variant", "Reference")))
        self.assertEqual([v[1] for v in values], [r"tiled\|vector", "literal &#124; | variant"])
        self.assertEqual([v[10] for v in values], ["Lab GPU | B & C", "Reference"])
        self.assertEqual([v[11] for v in values], ["12.4", "12.4"])

    def test_line_breaks_are_visible_without_splitting_a_record(self):
        values = self.values(self.report(
            ("tiled\ntrial 2", "GPU\r\nEngineering sample\n"),
            ("reference\rcontrol", "GPU")))
        self.assertEqual([v[1] for v in values], ["tiled ↵ trial 2", "reference ↵ control"])
        self.assertEqual(values[0][10:], ["GPU ↵ Engineering sample ↵", "12.4"])

    def test_plain_rows_keep_existing_columns_and_numbers(self):
        values = self.values(self.report(("tiled", "GPU"), ("naive", "GPU")))
        self.assertEqual(values[0], ["matmul", "tiled", "256", "0.5", "0.7", "1.4",
                                      "2", "8", "0.2", "PASS", "GPU", "12.4"])


if __name__ == "__main__":
    unittest.main()
